from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
DASHBOARD = ROOT / "dashboard"


REQUIRED_FILES = [
    PROCESSED / "peer_fundamentals_long.csv",
    PROCESSED / "peer_income_statement_long.csv",
    PROCESSED / "peer_balance_sheet_long.csv",
    PROCESSED / "peer_consensus_snapshot_clean.csv",

    RESULTS / "Integrated_Quant_Fundamental_Master.csv",
    RESULTS / "Integrated_Research_Scorecard.csv",
    RESULTS / "Consensus_Expectations_Intelligence.csv",

    RESULTS / "Monte_Carlo_Ranking_Robustness.csv",
    RESULTS / "Monte_Carlo_Leadership_100K.csv",

    RESULTS / "Final_Stochastic_Model_11B.csv",

    RESULTS / "Final_Model_Governance_Synthesis.csv",
    RESULTS / "Post_Simulation_Governance_Addendum_11C.csv",

    DASHBOARD / "PharmaQuant_Interactive_Research_Dashboard.html",
]


def main():

    failed = []

    for path in REQUIRED_FILES:

        if not path.exists():
            failed.append(
                f"Missing: {path}"
            )

    master_path = (
        RESULTS
        / "Integrated_Quant_Fundamental_Master.csv"
    )

    if master_path.exists():

        master = pd.read_csv(
            master_path
        )

        expected_companies = {
            "Glenmark",
            "Sun Pharma",
            "Cipla",
            "Dr Reddy's",
            "Lupin",
        }

        observed = set(
            master["Company"]
            .astype(str)
        )

        if observed != expected_companies:

            failed.append(
                "Integrated master company universe mismatch."
            )

        score = pd.to_numeric(
            master[
                "IntegratedResearchScore"
            ],
            errors="coerce",
        )

        if (
            score.isna().any()
            or not score.between(
                0,
                100,
            ).all()
        ):

            failed.append(
                "Integrated score contains invalid values."
            )

    gov_path = (
        RESULTS
        / "Post_Simulation_Governance_Addendum_11C.csv"
    )

    if gov_path.exists():

        gov = pd.read_csv(
            gov_path
        ).iloc[0]

        if (
            int(
                gov[
                    "PostSimulationChecksFailed"
                ]
            )
            != 0
        ):

            failed.append(
                "Post-simulation QA has failed checks."
            )

    if failed:

        print(
            "\nPIPELINE SMOKE TEST: FAIL\n"
        )

        for item in failed:
            print(
                f" - {item}"
            )

        raise SystemExit(1)

    print(
        "\nPIPELINE SMOKE TEST: PASS"
    )

    print(
        f"Required artifacts checked: "
        f"{len(REQUIRED_FILES)}"
    )


if __name__ == "__main__":
    main()