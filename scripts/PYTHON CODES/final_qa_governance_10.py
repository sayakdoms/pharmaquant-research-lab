from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 10
# FINAL ANALYTICAL QA & MODEL-GOVERNANCE SYNTHESIS
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES = PROJECT_ROOT / "figures"
DASHBOARD = PROJECT_ROOT / "dashboard"


# ============================================================
# INPUTS
# ============================================================

FILES = {
    "DataReadiness":
        RESULTS / "Python_Data_Readiness_Scorecard.csv",

    "IntegratedMaster":
        RESULTS / "Integrated_Quant_Fundamental_Master.csv",

    "IntegratedScorecard":
        RESULTS / "Integrated_Research_Scorecard.csv",

    "Expectations":
        RESULTS / "Consensus_Expectations_Intelligence.csv",

    "Consensus":
        RESULTS / "Consensus_Visualization_Master.csv",

    "ValuationComposite":
        RESULTS / "Glenmark_Composite_Valuation_Regime.csv",

    "ScenarioRobustness":
        RESULTS / "Glenmark_Fundamental_Valuation_Robustness.csv",

    "MonteCarloSystem":
        RESULTS / "Monte_Carlo_Ranking_System_Summary.csv",

    "MonteCarloRanks":
        RESULTS / "Monte_Carlo_Rank_Probabilities.csv",

    "MonteCarloRobustness":
        RESULTS / "Monte_Carlo_Ranking_Robustness.csv",

    "Explainability":
        RESULTS / "Integrated_Ranking_Explainability_Summary.csv",

    "RankStability":
        RESULTS / "Integrated_Rank_Stability.csv",

    "ScenarioRanks":
        RESULTS / "Glenmark_Scenario_Rank_Impact.csv",

    "ConsensusValidation":
        RESULTS / "Consensus_Snapshot_Validation.csv",
}


# ============================================================
# FILE EXISTENCE AUDIT
# ============================================================

qa_rows = []


def add_check(
    category,
    check,
    passed,
    observed="",
    expected="",
):

    qa_rows.append(
        {
            "Category": category,
            "Check": check,
            "Status": (
                "PASS"
                if passed
                else "FAIL"
            ),
            "Observed": observed,
            "Expected": expected,
        }
    )


for name, path in FILES.items():

    add_check(
        "File Integrity",
        f"{name} exists",
        path.exists(),
        str(path.name),
        "File must exist",
    )


missing_files = [
    name
    for name, path in FILES.items()
    if not path.exists()
]


if missing_files:

    raise FileNotFoundError(
        "Final QA cannot continue. "
        f"Missing: {missing_files}"
    )


# ============================================================
# LOAD
# ============================================================

DATA_READINESS = pd.read_csv(
    FILES["DataReadiness"]
)

MASTER = pd.read_csv(
    FILES["IntegratedMaster"]
)

SCORECARD = pd.read_csv(
    FILES["IntegratedScorecard"]
)

EXPECTATIONS = pd.read_csv(
    FILES["Expectations"]
)

CONSENSUS = pd.read_csv(
    FILES["Consensus"]
)

VALUATION = pd.read_csv(
    FILES["ValuationComposite"]
)

SCENARIO_ROBUSTNESS = pd.read_csv(
    FILES["ScenarioRobustness"]
)

MC_SYSTEM = pd.read_csv(
    FILES["MonteCarloSystem"]
)

MC_RANKS = pd.read_csv(
    FILES["MonteCarloRanks"]
)

MC_ROBUSTNESS = pd.read_csv(
    FILES["MonteCarloRobustness"]
)

EXPLAINABILITY = pd.read_csv(
    FILES["Explainability"]
)

RANK_STABILITY = pd.read_csv(
    FILES["RankStability"]
)

SCENARIO_RANKS = pd.read_csv(
    FILES["ScenarioRanks"]
)

CONSENSUS_VALIDATION = pd.read_csv(
    FILES["ConsensusValidation"]
)


# ============================================================
# EXPECTED COMPANIES
# ============================================================

EXPECTED_COMPANIES = {
    "Glenmark",
    "Sun Pharma",
    "Cipla",
    "Dr Reddy's",
    "Lupin",
}


# ============================================================
# COMPANY COVERAGE
# ============================================================

for name, df in {
    "Integrated Master": MASTER,
    "Expectations": EXPECTATIONS,
    "Consensus": CONSENSUS,
    "Monte Carlo Robustness": MC_ROBUSTNESS,
}.items():

    companies = set(
        df["Company"]
        .dropna()
        .astype(str)
    )

    add_check(
        "Company Coverage",
        f"{name} contains all 5 peers",
        companies == EXPECTED_COMPANIES,
        sorted(companies),
        sorted(EXPECTED_COMPANIES),
    )


# ============================================================
# DUPLICATE COMPANY CHECKS
# ============================================================

for name, df in {
    "Integrated Master": MASTER,
    "Expectations": EXPECTATIONS,
    "Consensus": CONSENSUS,
    "Monte Carlo Robustness": MC_ROBUSTNESS,
}.items():

    duplicates = int(
        df["Company"]
        .duplicated()
        .sum()
    )

    add_check(
        "Structural Integrity",
        f"{name} has no duplicate company rows",
        duplicates == 0,
        duplicates,
        0,
    )


# ============================================================
# SCORE RANGE CHECKS
# ============================================================

score_columns = [
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "IntegratedValuationScore",
    "QuantPerformanceScore",
    "RiskScore",
    "IntegratedResearchScore",
]


for column in score_columns:

    values = pd.to_numeric(
        MASTER[column],
        errors="coerce",
    )

    valid = values.dropna()

    passed = (
        len(valid) > 0
        and valid.between(
            0,
            100
        ).all()
    )

    add_check(
        "Score Validation",
        f"{column} within 0-100",
        passed,
        (
            f"{valid.min():.3f} to "
            f"{valid.max():.3f}"
            if len(valid)
            else "No values"
        ),
        "0 <= score <= 100",
    )


# ============================================================
# INTEGRATED RANK REPLICATION
# ============================================================

calculated_rank = (
    MASTER[
        "IntegratedResearchScore"
    ]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int)
)


stored_rank = pd.to_numeric(
    MASTER[
        "IntegratedResearchRank"
    ],
    errors="coerce",
).astype(int)


rank_match = (
    calculated_rank
    == stored_rank
).all()


add_check(
    "Ranking Integrity",
    "Integrated ranks reproduce from scores",
    rank_match,
    stored_rank.tolist(),
    calculated_rank.tolist(),
)


# ============================================================
# MODEL CONFIDENCE CONSISTENCY
# ============================================================

confidence = pd.to_numeric(
    MASTER[
        "ModelConfidenceScore"
    ],
    errors="coerce",
).dropna()


confidence_consistent = (
    len(confidence) == len(MASTER)
    and confidence.nunique() == 1
)


add_check(
    "Governance Integrity",
    "Model confidence is system-level and consistent",
    confidence_consistent,
    (
        float(confidence.iloc[0])
        if len(confidence)
        else np.nan
    ),
    "Same governance score for all peers",
)


# ============================================================
# CONSENSUS MATHEMATICAL VALIDATION
# ============================================================

for _, row in CONSENSUS.iterrows():

    company = row["Company"]

    buy = float(row["BuyCount"])
    hold = float(row["HoldCount"])
    sell = float(row["SellCount"])
    analyst_count = float(
        row["AnalystCount"]
    )

    count_sum = (
        buy
        + hold
        + sell
    )

    add_check(
        "Consensus Integrity",
        f"{company}: Buy+Hold+Sell = AnalystCount",
        abs(
            count_sum
            - analyst_count
        ) < 1e-9,
        count_sum,
        analyst_count,
    )


    if all(
        column in row.index
        for column in [
            "BuyShare",
            "HoldShare",
            "SellShare",
        ]
    ):

        share_sum = (
            float(row["BuyShare"])
            + float(row["HoldShare"])
            + float(row["SellShare"])
        )

        add_check(
            "Consensus Integrity",
            f"{company}: recommendation shares sum to 1",
            abs(
                share_sum
                - 1
            ) < 1e-8,
            share_sum,
            1.0,
        )


    if (
        "CurrentPrice"
        in row.index
        and
        "ConsensusTargetPrice"
        in row.index
    ):

        expected_upside = (
            float(
                row[
                    "ConsensusTargetPrice"
                ]
            )
            /
            float(
                row[
                    "CurrentPrice"
                ]
            )
            - 1
        )

        stored_upside = float(
            row[
                "TargetPriceUpside"
            ]
        )

        add_check(
            "Consensus Integrity",
            f"{company}: target-price upside formula",
            abs(
                expected_upside
                - stored_upside
            ) < 1e-8,
            stored_upside,
            expected_upside,
        )


# ============================================================
# MANUAL CONSENSUS VALIDATION CHECK
# ============================================================

if "ValidationPassed" in CONSENSUS_VALIDATION.columns:

    validation_values = (
        CONSENSUS_VALIDATION[
            "ValidationPassed"
        ]
        .astype(str)
        .str.lower()
        .isin(
            [
                "true",
                "1",
            ]
        )
    )

    add_check(
        "Source Validation",
        "All manually transcribed Bloomberg consensus rows validated",
        validation_values.all(),
        int(
            validation_values.sum()
        ),
        len(
            CONSENSUS_VALIDATION
        ),
    )


# ============================================================
# VALUATION COMPOSITE IDENTITY
# ============================================================

valuation_percentile = float(
    VALUATION[
        "MeanHistoricalPercentile"
    ].iloc[0]
)

valuation_attractiveness = float(
    VALUATION[
        "HistoricalValuationAttractiveness"
    ].iloc[0]
)


valuation_identity = (
    abs(
        valuation_attractiveness
        -
        (
            100
            - valuation_percentile
        )
    )
    < 1e-8
)


add_check(
    "Valuation Integrity",
    "Historical attractiveness = 100 - percentile",
    valuation_identity,
    valuation_attractiveness,
    100 - valuation_percentile,
)


# ============================================================
# PHASE 08 BASE SCENARIO CHECK
# ============================================================

base_integrated = float(
    MASTER.loc[
        MASTER["Company"]
        == "Glenmark",
        "IntegratedResearchScore",
    ]
    .iloc[0]
)


scenario_base = SCENARIO_RANKS[
    SCENARIO_RANKS[
        "Scenario"
    ]
    == "Base"
]


if not scenario_base.empty:

    scenario_base_score = float(
        scenario_base[
            "GlenmarkScore"
        ].iloc[0]
    )

    add_check(
        "Scenario Integrity",
        "Phase 08 Base score matches integrated Glenmark score",
        abs(
            scenario_base_score
            - base_integrated
        ) < 1e-8,
        scenario_base_score,
        base_integrated,
    )


# ============================================================
# PHASE 09 BASE REPLICATION
# ============================================================

mc_replication_status = str(
    MC_SYSTEM[
        "BaseReplicationStatus"
    ].iloc[0]
)


mc_replication_error = float(
    MC_SYSTEM[
        "MaximumBaseReplicationError"
    ].iloc[0]
)


add_check(
    "Monte Carlo Integrity",
    "Phase 09 base-score replication passes",
    (
        mc_replication_status
        == "PASS"
        and
        mc_replication_error
        <= 1e-8
    ),
    (
        f"{mc_replication_status}; "
        f"error={mc_replication_error:.12g}"
    ),
    "PASS with error <= 1e-8",
)


# ============================================================
# MONTE CARLO RANK PROBABILITIES SUM TO ONE
# ============================================================

probability_columns = [
    column
    for column in MC_RANKS.columns
    if column.startswith(
        "ProbabilityRank"
    )
]


for _, row in MC_RANKS.iterrows():

    probability_sum = pd.to_numeric(
        row[
            probability_columns
        ],
        errors="coerce",
    ).sum()

    add_check(
        "Monte Carlo Integrity",
        f"{row['Company']}: rank probabilities sum to 1",
        abs(
            probability_sum
            - 1
        ) < 1e-8,
        probability_sum,
        1.0,
    )


# ============================================================
# MONTE CARLO SIMULATION COUNT
# ============================================================

simulations = int(
    MC_SYSTEM[
        "Simulations"
    ].iloc[0]
)


add_check(
    "Monte Carlo Integrity",
    "Monte Carlo simulation count sufficient",
    simulations >= 10000,
    simulations,
    ">= 10,000",
)


# ============================================================
# OUTPUT / DASHBOARD ARTIFACT CHECKS
# ============================================================

important_figures = [
    "P12_Integrated_Research_Ranking.html",
    "P16_Integrated_Rank_Sensitivity.html",
    "P22_Target_Price_Upside.html",
    "P24_Analyst_Consensus_vs_Integrated_Research.html",
    "P26_Glenmark_Scenario_Score_Impact.html",
    "P28_Glenmark_Score_Sensitivity_Heatmap.html",
    "P31_Monte_Carlo_Rank_Probability_Heatmap.html",
    "P33_Monte_Carlo_Score_Distributions.html",
    "P35_Integrated_Score_Contribution_Decomposition.html",
    "P36_Ranking_Driver_Explainability_Heatmap.html",
]


for figure in important_figures:

    path = (
        FIGURES
        / figure
    )

    add_check(
        "Presentation Integrity",
        f"{figure} exists",
        path.exists(),
        figure,
        "HTML figure exists",
    )


dashboard_file = (
    DASHBOARD
    / "PharmaQuant_Interactive_Research_Dashboard.html"
)


add_check(
    "Presentation Integrity",
    "Phase 06 dashboard exists",
    dashboard_file.exists(),
    dashboard_file.name,
    "Dashboard HTML exists",
)


# ============================================================
# FINAL QA TABLE
# ============================================================

QA = pd.DataFrame(
    qa_rows
)


QA.to_csv(
    RESULTS
    / "Final_Analytical_QA_Checks.csv",
    index=False,
)


total_checks = len(QA)

passed_checks = int(
    (
        QA[
            "Status"
        ]
        == "PASS"
    ).sum()
)

failed_checks = (
    total_checks
    - passed_checks
)

qa_pass_rate = (
    100
    * passed_checks
    / total_checks
    if total_checks
    else 0
)


# ============================================================
# GOVERNANCE COMPONENTS
# ============================================================

data_readiness = float(
    DATA_READINESS[
        "DataReadinessScore"
    ].iloc[0]
)


model_confidence = float(
    confidence.iloc[0]
)


scenario_robustness = float(
    SCENARIO_ROBUSTNESS[
        "FundamentalValuationRobustness"
    ].iloc[0]
)


monte_carlo_robustness = float(
    MC_SYSTEM[
        "MonteCarloRankingRobustnessScore"
    ].iloc[0]
)


# Transparent governance synthesis weights.
#
# Data readiness          20%
# MATLAB model governance 25%
# Phase 08 robustness     15%
# Phase 09 robustness     20%
# Final QA pass rate      20%

GOVERNANCE_WEIGHTS = {
    "DataReadiness": 0.20,
    "ModelConfidence": 0.25,
    "ScenarioRobustness": 0.15,
    "MonteCarloRobustness": 0.20,
    "FinalQAPassRate": 0.20,
}


final_governance_score = (
    data_readiness
    * GOVERNANCE_WEIGHTS[
        "DataReadiness"
    ]
    +
    model_confidence
    * GOVERNANCE_WEIGHTS[
        "ModelConfidence"
    ]
    +
    scenario_robustness
    * GOVERNANCE_WEIGHTS[
        "ScenarioRobustness"
    ]
    +
    monte_carlo_robustness
    * GOVERNANCE_WEIGHTS[
        "MonteCarloRobustness"
    ]
    +
    qa_pass_rate
    * GOVERNANCE_WEIGHTS[
        "FinalQAPassRate"
    ]
)


if failed_checks > 0:

    governance_status = (
        "REVIEW REQUIRED"
    )

elif final_governance_score >= 90:

    governance_status = (
        "STRONG / PUBLICATION READY"
    )

elif final_governance_score >= 80:

    governance_status = (
        "ROBUST / PUBLICATION READY WITH DISCLOSURES"
    )

else:

    governance_status = (
        "ACCEPTABLE WITH MATERIAL LIMITATIONS"
    )


GOVERNANCE = pd.DataFrame(
    [
        {
            "DataReadinessScore":
                data_readiness,

            "MATLABModelConfidence":
                model_confidence,

            "FundamentalValuationRobustness":
                scenario_robustness,

            "MonteCarloRankingRobustness":
                monte_carlo_robustness,

            "FinalQAPassRate":
                qa_pass_rate,

            "FinalGovernanceScore":
                final_governance_score,

            "TotalQAChecks":
                total_checks,

            "PassedQAChecks":
                passed_checks,

            "FailedQAChecks":
                failed_checks,

            "GovernanceStatus":
                governance_status,
        }
    ]
)


GOVERNANCE.to_csv(
    RESULTS
    / "Final_Model_Governance_Synthesis.csv",
    index=False,
)


# ============================================================
# FINAL RESEARCH FACTS
# ============================================================

leader = (
    MASTER
    .sort_values(
        "IntegratedResearchScore",
        ascending=False,
    )
    .iloc[0]
)


glenmark = (
    MASTER[
        MASTER[
            "Company"
        ]
        == "Glenmark"
    ]
    .iloc[0]
)


expectation_leader = (
    EXPECTATIONS
    .sort_values(
        "ExpectationsScore",
        ascending=False,
    )
    .iloc[0]
)


analyst_leader = (
    CONSENSUS
    .sort_values(
        "AnalystConsensusScore",
        ascending=False,
    )
    .iloc[0]
)


upside_leader = (
    CONSENSUS
    .sort_values(
        "TargetPriceUpside",
        ascending=False,
    )
    .iloc[0]
)


mc_leader = str(
    MC_SYSTEM[
        "MostFrequentMonteCarloLeader"
    ].iloc[0]
)


mc_leader_probability = float(
    MC_SYSTEM[
        "LeaderProbability"
    ].iloc[0]
)


FACTS = pd.DataFrame(
    [
        {
            "TopIntegratedCompany":
                leader[
                    "Company"
                ],

            "TopIntegratedScore":
                leader[
                    "IntegratedResearchScore"
                ],

            "TopExpectationsCompany":
                expectation_leader[
                    "Company"
                ],

            "TopExpectationsScore":
                expectation_leader[
                    "ExpectationsScore"
                ],

            "TopAnalystConsensusCompany":
                analyst_leader[
                    "Company"
                ],

            "TopAnalystConsensusScore":
                analyst_leader[
                    "AnalystConsensusScore"
                ],

            "HighestTargetUpsideCompany":
                upside_leader[
                    "Company"
                ],

            "HighestTargetUpside":
                upside_leader[
                    "TargetPriceUpside"
                ],

            "GlenmarkIntegratedScore":
                glenmark[
                    "IntegratedResearchScore"
                ],

            "GlenmarkQuantScore":
                glenmark[
                    "QuantPerformanceScore"
                ],

            "GlenmarkHistoricalValuationPercentile":
                valuation_percentile,

            "MonteCarloLeader":
                mc_leader,

            "MonteCarloLeaderProbability":
                mc_leader_probability,

            "FinalGovernanceScore":
                final_governance_score,

            "GovernanceStatus":
                governance_status,
        }
    ]
)


FACTS.to_csv(
    RESULTS
    / "Final_Research_Facts.csv",
    index=False,
)


# ============================================================
# CONSOLE REPORT
# ============================================================

print("=" * 86)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 10 - FINAL ANALYTICAL QA & GOVERNANCE SYNTHESIS")
print("=" * 86)


print("\nFINAL QA SUMMARY\n")


print(
    f"Total QA checks:     "
    f"{total_checks}"
)

print(
    f"Passed:              "
    f"{passed_checks}"
)

print(
    f"Failed:              "
    f"{failed_checks}"
)

print(
    f"QA pass rate:        "
    f"{qa_pass_rate:.1f}%"
)


if failed_checks:

    print(
        "\nFAILED CHECKS\n"
    )

    print(
        QA[
            QA[
                "Status"
            ]
            == "FAIL"
        ].to_string(
            index=False
        )
    )


print(
    "\n"
    + "=" * 86
)


print(
    " FINAL MODEL-GOVERNANCE SYNTHESIS"
)


print(
    "=" * 86
)


print(
    GOVERNANCE.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 86
)


print(
    " FINAL RESEARCH SNAPSHOT"
)


print(
    "=" * 86
)


print(
    f"Integrated leader:             "
    f"{leader['Company']} "
    f"({leader['IntegratedResearchScore']:.1f}/100)"
)


print(
    f"Forward expectations leader:   "
    f"{expectation_leader['Company']} "
    f"({expectation_leader['ExpectationsScore']:.1f}/100)"
)


print(
    f"Analyst consensus leader:      "
    f"{analyst_leader['Company']} "
    f"({analyst_leader['AnalystConsensusScore']:.1f}/100)"
)


print(
    f"Highest target upside:         "
    f"{upside_leader['Company']} "
    f"({upside_leader['TargetPriceUpside']:.1%})"
)


print(
    f"Glenmark integrated score:     "
    f"{glenmark['IntegratedResearchScore']:.1f}/100"
)


print(
    f"Glenmark quant score:          "
    f"{glenmark['QuantPerformanceScore']:.1f}/100"
)


print(
    f"Glenmark valuation percentile: "
    f"{valuation_percentile:.1f}"
)


print(
    f"Monte Carlo leader:            "
    f"{mc_leader} "
    f"({mc_leader_probability:.1%} rank #1)"
)


print(
    f"FINAL GOVERNANCE SCORE:        "
    f"{final_governance_score:.1f}/100"
)


print(
    f"STATUS:                        "
    f"{governance_status}"
)


print(
    "\n"
    + "=" * 86
)


print(
    " PHASE 10 COMPLETE"
)


print(
    "=" * 86
)


print("\nOutputs saved:")

print(
    "  results/"
    "Final_Analytical_QA_Checks.csv"
)

print(
    "  results/"
    "Final_Model_Governance_Synthesis.csv"
)

print(
    "  results/"
    "Final_Research_Facts.csv"
)


print("\nNEXT:")

print(
    "Integrate Phase 08-10 vulnerability, "
    "Monte Carlo and governance outputs into "
    "the Streamlit app and executive dashboard."
)