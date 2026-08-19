from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

SCRIPT_DIR = ROOT / "scripts" / "PYTHON CODES"


PIPELINE = [
    "fundamental_data_audit_01.py",
    "peer_fundamental_analytics_02.py",
    "glenmark_valuation_regime_03.py",
    "integrated_research_engine_04.py",
    "python_phase_05b_consensus_builder.py",
    "consensus_expectations_intelligence_05.py",
    "consensus_visualization_extension_05C.py",
    "interactive_research_dashboard_06.py",
    "fundamental_valuation_vulnerability_08.py",
    "monte_carlo_ranking_explainability_09.py",
    "final_qa_governance_10.py",
    "stochastic_simulation_lab_11.py",
    "stochastic_model_comparison_11A.py",
    "final_calibrated_bootstrap_11B.py",
    "post_simulation_qa_11C.py",
]


def run_script(filename: str) -> None:

    path = SCRIPT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Pipeline script missing: {path}"
        )

    print("\n" + "=" * 90)
    print(f" RUNNING: {filename}")
    print("=" * 90)

    result = subprocess.run(
        [
            PYTHON,
            str(path),
        ],
        cwd=ROOT,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{filename} failed with exit code "
            f"{result.returncode}"
        )

    print(
        f"\nPASS: {filename}"
    )


def main() -> None:

    print("=" * 90)
    print(" PHARMAQUANT RESEARCH LAB")
    print(" FULL PYTHON PIPELINE ORCHESTRATOR")
    print("=" * 90)

    print(
        f"\nPython interpreter:\n{PYTHON}"
    )

    print(
        f"\nProject root:\n{ROOT}"
    )

    for filename in PIPELINE:
        run_script(filename)

    print("\n" + "=" * 90)
    print(" FULL PYTHON PIPELINE COMPLETE")
    print("=" * 90)

    print(
        f"\nScripts executed successfully: "
        f"{len(PIPELINE)}"
    )

    print(
        "\nFinal interactive app:"
    )

    print(
        'streamlit run '
        '"scripts\\PYTHON CODES\\'
        'streamlit_research_app_FINAL_10B.py"'
    )


if __name__ == "__main__":
    main()