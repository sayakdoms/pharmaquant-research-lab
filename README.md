# PharmaQuant Research Lab

**Integrated quantitative, fundamental, valuation, expectations, simulation, and model-governance research framework for Indian pharmaceutical equities.**

PharmaQuant combines a MATLAB quantitative research engine with a Python research-intelligence layer to study Glenmark Pharmaceuticals, Sun Pharma, Cipla, Dr. Reddy's Laboratories, and Lupin.

The project is a **research framework, not an automated investment-recommendation system**.

## Highlights

- Bloomberg-derived market and fundamental research inputs
- MATLAB return, beta, portfolio, OOS, VaR/ES, GARCH, Student-t, and FHS research
- Bloomberg beta replication and specification sensitivity
- Python peer-fundamental KPI and valuation-regime analytics
- Integrated quant + fundamental scoring
- Forward expectations and analyst-consensus intelligence
- Deterministic vulnerability analysis
- 20,000 randomized-weight Monte Carlo ranking analysis
- 100,000-simulation rank-convergence validation
- Explainability and pillar-contribution decomposition
- Four-model stochastic comparison
- Final empirical-bootstrap stochastic engine
- 67/67 core QA checks passed
- 44/44 post-simulation QA checks passed
- Final governance score: **93.9 / 100 — Strong / Publication Ready**

## Final Research Snapshot

| Research lens | Result |
|---|---|
| Integrated research leader | Sun Pharma — 76.6 / 100 |
| Forward expectations leader | Sun Pharma — 92.9 / 100 |
| Analyst-consensus leader | Glenmark — 90.9 / 100 |
| Highest consensus target upside | Sun Pharma — 16.8% |
| Glenmark quant-performance score | 100 / 100 |
| Glenmark integrated score | 50.0 / 100 |
| Glenmark historical valuation percentile | 70.1 |
| 100k Monte Carlo leader | Sun Pharma — ~83.3% Rank #1 probability |
| Final stochastic model | Empirical Bootstrap |
| Final bootstrap clipping rate | 7.58% |
| Final governance score | 93.9 / 100 |

## Architecture

```mermaid
flowchart LR
    A[Market & Fundamental Inputs] --> B[MATLAB Quant Engine]
    A --> C[Python Fundamental Engine]
    B --> D[Integrated Research Layer]
    C --> D
    D --> E[Scenario Vulnerability]
    D --> F[Monte Carlo Ranking]
    D --> G[Explainability]
    E --> H[Stochastic Model Comparison]
    F --> H
    H --> I[Final Empirical Bootstrap]
    I --> J[Governance & QA]
    J --> K[HTML Dashboard]
    J --> L[Streamlit Research App]
```

## Repository Structure

```text
PharmaQuant_Research_Lab/
├── dashboard/
├── docs/
├── figures/
├── results/
├── scripts/
│   ├── MATLAB CODES/
│   └── PYTHON CODES/
├── tests/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── run_all_python.py
```

## Run the Python Pipeline

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\run_all_python.py
python .\tests\test_pipeline_outputs.py
python -m compileall .\scripts ".\run_all_python.py" .\tests
streamlit run ".\scripts\PYTHON CODES\streamlit_research_app_FINAL_10B.py"
```

## Governance

- Data readiness: **97.75 / 100**
- MATLAB model confidence: **90.74 / 100**
- Fundamental/valuation robustness: **83.14 / 100**
- Monte Carlo ranking robustness: **82.82 / 100**
- Core QA: **67 / 67 passed**
- Post-simulation QA: **44 / 44 passed**
- Final governance: **93.9 / 100**

## Important Interpretation Notes

PharmaQuant does **not** claim that historical returns predict future performance, consensus targets are guaranteed outcomes, simulated price distributions are objective market probabilities, or an integrated score is equivalent to a buy/sell recommendation.

## Data & Licensing

Raw Bloomberg Terminal exports, screenshots, and other restricted source material are intentionally excluded from the public repository. Users reproducing the analysis must supply their own appropriately licensed source data.

## Author

**Sayak Pranab Ghosh**  
Department of Management Studies, IIT Roorkee

## License

Code and original documentation are released under the MIT License unless otherwise stated. Third-party data and proprietary source material are not covered by this license.
