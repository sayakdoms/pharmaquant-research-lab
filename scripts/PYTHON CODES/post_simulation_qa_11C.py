from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 11C
# POST-SIMULATION QA & GOVERNANCE ADDENDUM
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"


# ============================================================
# INPUT FILES
# ============================================================

FILES = {
    "phase10_governance":
        RESULTS / "Final_Model_Governance_Synthesis.csv",

    "phase10_qa":
        RESULTS / "Final_Analytical_QA_Checks.csv",

    "convergence":
        RESULTS / "Monte_Carlo_Rank_Convergence_100K.csv",

    "leadership_100k":
        RESULTS / "Monte_Carlo_Leadership_100K.csv",

    "simulation_governance":
        RESULTS / "Stochastic_Simulation_Governance.csv",

    "model_comparison":
        RESULTS / "Stochastic_Model_Comparison_11A.csv",

    "preferred_model":
        RESULTS / "Stochastic_Preferred_Model_11A.csv",

    "final_bootstrap_sensitivity":
        RESULTS / "Final_Bootstrap_Valuation_Sensitivity_11B.csv",

    "final_stochastic_model":
        RESULTS / "Final_Stochastic_Model_11B.csv",
}


# ============================================================
# QA CHECK COLLECTION
# ============================================================

checks = []


def add_check(
    category,
    check,
    passed,
    observed="",
    expected="",
):

    checks.append(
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


# ============================================================
# FILE EXISTENCE
# ============================================================

for name, path in FILES.items():

    add_check(
        "File Integrity",
        f"{name} exists",
        path.exists(),
        path.name,
        "Required file exists",
    )


missing = [
    name
    for name, path in FILES.items()
    if not path.exists()
]


if missing:

    raise FileNotFoundError(
        "Phase 11C cannot continue. Missing: "
        f"{missing}"
    )


# ============================================================
# LOAD
# ============================================================

PHASE10 = pd.read_csv(
    FILES["phase10_governance"]
)

PHASE10_QA = pd.read_csv(
    FILES["phase10_qa"]
)

CONVERGENCE = pd.read_csv(
    FILES["convergence"]
)

LEADERSHIP = pd.read_csv(
    FILES["leadership_100k"]
)

SIM_GOV = pd.read_csv(
    FILES["simulation_governance"]
)

MODEL_COMPARISON = pd.read_csv(
    FILES["model_comparison"]
)

PREFERRED = pd.read_csv(
    FILES["preferred_model"]
)

SENSITIVITY = pd.read_csv(
    FILES["final_bootstrap_sensitivity"]
)

FINAL = pd.read_csv(
    FILES["final_stochastic_model"]
)


# ============================================================
# PHASE 10 BASE QA RETENTION
# ============================================================

phase10_failed = int(
    PHASE10[
        "FailedQAChecks"
    ].iloc[0]
)


phase10_pass_rate = float(
    PHASE10[
        "FinalQAPassRate"
    ].iloc[0]
)


add_check(
    "Prior Governance",
    "Phase 10 retained zero failed QA checks",
    phase10_failed == 0,
    phase10_failed,
    0,
)


add_check(
    "Prior Governance",
    "Phase 10 retained 100% QA pass rate",
    abs(
        phase10_pass_rate - 100
    ) < 1e-8,
    phase10_pass_rate,
    100,
)


# ============================================================
# 100K CONVERGENCE
# ============================================================

p50 = (
    CONVERGENCE[
        CONVERGENCE["Simulations"]
        == 50000
    ]
    .set_index("Company")[
        "ProbabilityRank1"
    ]
)


p100 = (
    CONVERGENCE[
        CONVERGENCE["Simulations"]
        == 100000
    ]
    .set_index("Company")[
        "ProbabilityRank1"
    ]
)


max_change = float(
    (
        p100
        - p50
    )
    .abs()
    .max()
)


add_check(
    "Monte Carlo Convergence",
    "50k to 100k Rank-1 probabilities change <= 0.5%",
    max_change <= 0.005,
    f"{max_change:.6%}",
    "<= 0.500000%",
)


prob_sum = float(
    LEADERSHIP[
        "ProbabilityRank1_100K"
    ].sum()
)


add_check(
    "Monte Carlo Convergence",
    "100k leadership probabilities sum to 1",
    abs(
        prob_sum - 1
    ) < 1e-8,
    prob_sum,
    1.0,
)


sun_row = LEADERSHIP[
    LEADERSHIP["Company"]
    == "Sun Pharma"
]


add_check(
    "Monte Carlo Convergence",
    "Sun Pharma remains most frequent 100k leader",
    (
        not sun_row.empty
        and
        LEADERSHIP
        .sort_values(
            "ProbabilityRank1_100K",
            ascending=False,
        )
        .iloc[0]["Company"]
        == "Sun Pharma"
    ),
    (
        LEADERSHIP
        .sort_values(
            "ProbabilityRank1_100K",
            ascending=False,
        )
        .iloc[0]["Company"]
    ),
    "Sun Pharma",
)


# ============================================================
# PHASE 11A MODEL-SELECTION QA
# ============================================================

preferred_model = str(
    PREFERRED[
        "PreferredModel"
    ].iloc[0]
)


preferred_clipping = float(
    PREFERRED[
        "PreferredClippingRate"
    ].iloc[0]
)


add_check(
    "Stochastic Model Selection",
    "Empirical Bootstrap selected as preferred model",
    preferred_model
    == "Empirical Bootstrap",
    preferred_model,
    "Empirical Bootstrap",
)


add_check(
    "Stochastic Model Selection",
    "Preferred model clipping <= 10%",
    preferred_clipping <= 0.10,
    f"{preferred_clipping:.2%}",
    "<= 10%",
)


passing_models = (
    MODEL_COMPARISON[
        MODEL_COMPARISON[
            "HardGovernanceStatus"
        ]
        == "PASS"
    ]
)


add_check(
    "Stochastic Model Selection",
    "At least one stochastic specification passes hard governance",
    len(passing_models) >= 1,
    len(passing_models),
    ">= 1",
)


preferred_governance = float(
    PREFERRED[
        "PreferredGovernanceScore"
    ].iloc[0]
)


add_check(
    "Stochastic Model Selection",
    "Preferred model governance score >= 90",
    preferred_governance >= 90,
    preferred_governance,
    ">= 90",
)


# ============================================================
# PHASE 11B FINAL MODEL QA
# ============================================================

final_model = str(
    FINAL[
        "PreferredModel"
    ].iloc[0]
)


final_kappa = float(
    FINAL[
        "FinalPEMeanReversionStrength"
    ].iloc[0]
)


final_clipping = float(
    FINAL[
        "ClippingRate"
    ].iloc[0]
)


calibration_status = str(
    FINAL[
        "CalibrationStatus"
    ].iloc[0]
)


add_check(
    "Final Stochastic Engine",
    "Final engine remains Empirical Bootstrap",
    final_model
    == "Empirical Bootstrap",
    final_model,
    "Empirical Bootstrap",
)


add_check(
    "Final Stochastic Engine",
    "Final central P/E mean reversion remains pre-specified 50%",
    abs(
        final_kappa
        - 0.50
    ) < 1e-12,
    final_kappa,
    0.50,
)


add_check(
    "Final Stochastic Engine",
    "Final fundamental clipping <= 10%",
    final_clipping <= 0.10,
    f"{final_clipping:.2%}",
    "<= 10%",
)


add_check(
    "Final Stochastic Engine",
    "Calibration status is robust",
    calibration_status
    == "ROBUST WITH VALUATION SENSITIVITY",
    calibration_status,
    "ROBUST WITH VALUATION SENSITIVITY",
)


# ============================================================
# SENSITIVITY CHECKS
# ============================================================

expected_kappas = {
    0.25,
    0.50,
    0.75,
}


observed_kappas = set(
    pd.to_numeric(
        SENSITIVITY[
            "PEMeanReversionStrength"
        ],
        errors="coerce",
    )
    .dropna()
)


add_check(
    "Sensitivity Integrity",
    "25/50/75% valuation calibrations all present",
    observed_kappas
    == expected_kappas,
    sorted(observed_kappas),
    sorted(expected_kappas),
)


score_median_range = float(
    FINAL[
        "ScoreMedianSensitivityRange"
    ].iloc[0]
)


top3_range = float(
    FINAL[
        "Top3ProbabilitySensitivityRange"
    ].iloc[0]
)


price_range = float(
    FINAL[
        "MedianPriceSensitivityRange"
    ].iloc[0]
)


add_check(
    "Sensitivity Integrity",
    "Integrated-score median sensitivity <= 5 points",
    score_median_range <= 5,
    score_median_range,
    "<= 5",
)


add_check(
    "Sensitivity Integrity",
    "Top-3 probability sensitivity <= 5 percentage points",
    top3_range <= 0.05,
    f"{top3_range:.2%}",
    "<= 5%",
)


add_check(
    "Sensitivity Integrity",
    "Price sensitivity is explicitly non-zero",
    price_range > 0,
    price_range,
    "> 0",
)


# ============================================================
# PROBABILITY RANGE QA
# ============================================================

probability_columns = [
    "ProbabilityPositiveReturn",
    "ProbabilityLoss20Pct",
    "ProbabilityGain20Pct",
    "ProbabilityAboveConsensusTarget",
    "ProbabilityScoreAbove50",
    "ProbabilityTop3",
    "ProbabilityRank4",
    "ProbabilityRank5",
]


for column in probability_columns:

    value = float(
        FINAL[
            column
        ].iloc[0]
    )

    add_check(
        "Probability Integrity",
        f"{column} lies in [0,1]",
        0 <= value <= 1,
        value,
        "0 <= probability <= 1",
    )


rank_probability_sum = (
    float(
        FINAL[
            "ProbabilityTop3"
        ].iloc[0]
    )
    +
    float(
        FINAL[
            "ProbabilityRank4"
        ].iloc[0]
    )
    +
    float(
        FINAL[
            "ProbabilityRank5"
        ].iloc[0]
    )
)


add_check(
    "Probability Integrity",
    "Top3 + Rank4 + Rank5 probabilities sum to 1",
    abs(
        rank_probability_sum
        - 1
    ) < 1e-8,
    rank_probability_sum,
    1.0,
)


# ============================================================
# PRICE QUANTILE ORDER
# ============================================================

price05 = float(
    FINAL["PriceP05"].iloc[0]
)

price50 = float(
    FINAL["PriceMedian"].iloc[0]
)

price95 = float(
    FINAL["PriceP95"].iloc[0]
)


add_check(
    "Distribution Integrity",
    "Price quantiles ordered P05 <= P50 <= P95",
    price05
    <= price50
    <= price95,
    f"{price05:.2f}, {price50:.2f}, {price95:.2f}",
    "Ascending quantiles",
)


score05 = float(
    FINAL["ScoreP05"].iloc[0]
)

score50 = float(
    FINAL["ScoreMedian"].iloc[0]
)

score95 = float(
    FINAL["ScoreP95"].iloc[0]
)


add_check(
    "Distribution Integrity",
    "Score quantiles ordered P05 <= P50 <= P95",
    score05
    <= score50
    <= score95,
    f"{score05:.2f}, {score50:.2f}, {score95:.2f}",
    "Ascending quantiles",
)


# ============================================================
# IMPORTANT FIGURE CHECKS
# ============================================================

important_figures = [
    "P37_Monte_Carlo_Rank1_Convergence.html",
    "P44_Stochastic_Model_Clipping_Comparison.html",
    "P47_Stochastic_Model_Governance_Ranking.html",
    "P49_PE_Mean_Reversion_Price_Sensitivity.html",
    "P50_Final_Bootstrap_Price_Quantiles.html",
    "P51_Final_Bootstrap_Rank_Sensitivity.html",
    "P53_Final_Bootstrap_Score_Quantiles.html",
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


# ============================================================
# QA RESULTS
# ============================================================

QA = pd.DataFrame(
    checks
)


QA.to_csv(
    RESULTS
    / "Post_Simulation_QA_11C.csv",
    index=False,
)


total = len(QA)

passed = int(
    (
        QA["Status"]
        == "PASS"
    ).sum()
)

failed = (
    total - passed
)

pass_rate = (
    100
    * passed
    / total
)


# ============================================================
# UPDATED GOVERNANCE SCORE
#
# Phase 10 score remains preserved.
# This is a post-simulation governance addendum.
# ============================================================

phase10_score = float(
    PHASE10[
        "FinalGovernanceScore"
    ].iloc[0]
)


convergence_score = np.clip(
    100
    * (
        1
        -
        MAX(
            max_change,
            0
        )
        /
        0.01
    ),
    0,
    100,
) if False else None


# More transparent bounded formulation:
convergence_score = float(
    np.clip(
        100
        - (
            max_change
            * 10000
        ),
        0,
        100,
    )
)


simulation_model_score = (
    preferred_governance
)


final_calibration_score = (
    100
    if calibration_status
    == "ROBUST WITH VALUATION SENSITIVITY"
    else 70
)


UPDATED_GOVERNANCE_SCORE = (
    0.60
    * phase10_score
    +
    0.15
    * convergence_score
    +
    0.15
    * simulation_model_score
    +
    0.10
    * pass_rate
)


if (
    failed == 0
    and
    UPDATED_GOVERNANCE_SCORE
    >= 90
):

    UPDATED_STATUS = (
        "STRONG / PUBLICATION READY"
    )

elif failed == 0:

    UPDATED_STATUS = (
        "ROBUST / PUBLICATION READY WITH DISCLOSURES"
    )

else:

    UPDATED_STATUS = (
        "REVIEW REQUIRED"
    )


UPDATED = pd.DataFrame(
    [
        {
            "OriginalPhase10GovernanceScore":
                phase10_score,

            "RankConvergenceScore":
                convergence_score,

            "PreferredStochasticModelGovernance":
                simulation_model_score,

            "FinalBootstrapCalibrationScore":
                final_calibration_score,

            "PostSimulationQAPassRate":
                pass_rate,

            "UpdatedGovernanceScore":
                UPDATED_GOVERNANCE_SCORE,

            "PostSimulationChecks":
                total,

            "PostSimulationChecksPassed":
                passed,

            "PostSimulationChecksFailed":
                failed,

            "FinalStochasticModel":
                final_model,

            "FinalPEMeanReversion":
                final_kappa,

            "FinalClippingRate":
                final_clipping,

            "UpdatedGovernanceStatus":
                UPDATED_STATUS,
        }
    ]
)


UPDATED.to_csv(
    RESULTS
    / "Post_Simulation_Governance_Addendum_11C.csv",
    index=False,
)


# ============================================================
# FINAL PUBLICATION FACTS ADDENDUM
# ============================================================

FACTS = pd.DataFrame(
    [
        {
            "RankSimulationCount":
                100000,

            "RankConvergenceMaxChange50kTo100k":
                max_change,

            "PreferredStochasticModel":
                final_model,

            "PreferredModelGovernanceScore":
                preferred_governance,

            "FinalStochasticPaths":
                int(
                    FINAL[
                        "Paths"
                    ].iloc[0]
                ),

            "FinalClippingRate":
                final_clipping,

            "FinalPEMeanReversion":
                final_kappa,

            "FinalScoreP05":
                score05,

            "FinalScoreMedian":
                score50,

            "FinalScoreP95":
                score95,

            "FinalPriceP05":
                price05,

            "FinalPriceMedian":
                price50,

            "FinalPriceP95":
                price95,

            "ProbabilityPositiveReturn":
                FINAL[
                    "ProbabilityPositiveReturn"
                ].iloc[0],

            "ProbabilityLoss20Pct":
                FINAL[
                    "ProbabilityLoss20Pct"
                ].iloc[0],

            "ProbabilityTop3":
                FINAL[
                    "ProbabilityTop3"
                ].iloc[0],

            "UpdatedGovernanceScore":
                UPDATED_GOVERNANCE_SCORE,

            "UpdatedGovernanceStatus":
                UPDATED_STATUS,
        }
    ]
)


FACTS.to_csv(
    RESULTS
    / "Final_Simulation_Publication_Facts_11C.csv",
    index=False,
)


# ============================================================
# CONSOLE OUTPUT
# ============================================================

print("=" * 94)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 11C - POST-SIMULATION QA ADDENDUM")
print("=" * 94)


print("\nPOST-SIMULATION QA SUMMARY\n")


print(
    f"QA checks:          {total}"
)

print(
    f"Passed:             {passed}"
)

print(
    f"Failed:             {failed}"
)

print(
    f"Pass rate:          {pass_rate:.1f}%"
)


if failed > 0:

    print("\nFAILED CHECKS\n")

    print(
        QA[
            QA[
                "Status"
            ]
            == "FAIL"
        ]
        .to_string(
            index=False
        )
    )


print(
    "\n"
    + "=" * 94
)


print(
    " FINAL SIMULATION GOVERNANCE"
)


print(
    "=" * 94
)


print(
    f"100k ranking convergence:      "
    f"{max_change:.4%} max 50k->100k movement"
)

print(
    f"Preferred stochastic model:    "
    f"{final_model}"
)

print(
    f"Preferred model governance:    "
    f"{preferred_governance:.1f}/100"
)

print(
    f"Final clipping rate:           "
    f"{final_clipping:.2%}"
)

print(
    f"Final P/E mean reversion:      "
    f"{final_kappa:.0%}"
)

print(
    f"Post-simulation QA:            "
    f"{pass_rate:.1f}%"
)

print(
    f"UPDATED GOVERNANCE SCORE:      "
    f"{UPDATED_GOVERNANCE_SCORE:.1f}/100"
)

print(
    f"STATUS:                        "
    f"{UPDATED_STATUS}"
)


print(
    "\n"
    + "=" * 94
)


print(
    " PHASE 11C COMPLETE"
)


print(
    "=" * 94
)


print("\nOutputs saved:")

print(
    "  results/"
    "Post_Simulation_QA_11C.csv"
)

print(
    "  results/"
    "Post_Simulation_Governance_Addendum_11C.csv"
)

print(
    "  results/"
    "Final_Simulation_Publication_Facts_11C.csv"
)


print("\nNEXT:")

print(
    "Phase 10B - Final dashboard + Streamlit integration."
)