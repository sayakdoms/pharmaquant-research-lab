# Architecture

```mermaid
flowchart TD
    A[Licensed Market & Fundamental Inputs]
    A --> B[MATLAB Quant Engine]
    A --> C[Python Fundamental Engine]
    B --> D[Integrated Research Engine]
    C --> D
    D --> E[Scenario Vulnerability]
    D --> F[Monte Carlo Ranking]
    D --> G[Explainability]
    E --> H[Stochastic Simulation]
    F --> H
    H --> I[Four-Model Comparison]
    I --> J[Final Empirical Bootstrap]
    J --> K[Post-Simulation QA]
    K --> L[Executive HTML Dashboard]
    K --> M[Final Streamlit Research App]
```

## MATLAB
Data audit → returns → beta replication → portfolio optimization → OOS → tail risk → GARCH → heavy tails → model governance.

## Python
Fundamental audit → peer analytics → valuation regime → integration → expectations → consensus → vulnerability → Monte Carlo → explainability → stochastic comparison → final bootstrap → QA → dashboard/app.

## Reproducibility

```powershell
python .\run_all_python.py
python .\tests\test_pipeline_outputs.py
python -m compileall .\scripts ".\run_all_python.py" .\tests
```
