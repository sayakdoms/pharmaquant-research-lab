# PharmaQuant Research Lab

[![MATLAB](https://img.shields.io/badge/MATLAB-R2026a-orange)](https://www.mathworks.com/products/matlab.html)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Research_App-ff4b4b)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Analytics-3f4f75)](https://plotly.com/python/)
[![QA](https://img.shields.io/badge/QA-111%2F111_Passed-success)](#model-governance)
[![Governance](https://img.shields.io/badge/Governance-93.9%2F100-success)](#model-governance)
[![Status](https://img.shields.io/badge/Status-Publication_Ready-success)](#)

> **Integrated quantitative, fundamental, valuation, expectations, simulation, explainability, and model-governance research platform for Indian pharmaceutical equities.**

PharmaQuant combines a **MATLAB quantitative-finance engine** with a **Python research-intelligence layer** to study Glenmark Pharmaceuticals, Sun Pharma, Cipla, Dr. Reddy's Laboratories, and Lupin.

The project is deliberately designed as a **research framework — not an automated investment-recommendation system**. The focus is on transparent assumptions, out-of-sample validation, robustness, disagreement between research lenses, and explicit model governance.

## Executive Research Dashboard

![PharmaQuant MATLAB Executive Dashboard](figures/50_Final_MATLAB_Executive_Dashboard.png)

The repository also contains a standalone interactive HTML dashboard at [`dashboard/PharmaQuant_Interactive_Research_Dashboard.html`](dashboard/PharmaQuant_Interactive_Research_Dashboard.html) and a final 12-tab Streamlit research application in [`scripts/PYTHON CODES/streamlit_research_app_FINAL_10B.py`](scripts/PYTHON%20CODES/streamlit_research_app_FINAL_10B.py).

## Final Research Snapshot

| Research lens | Result |
|---|---:|
| Integrated research leader | **Sun Pharma — 76.6 / 100** |
| Forward expectations leader | **Sun Pharma — 92.9 / 100** |
| Analyst-consensus leader | **Glenmark — 90.9 / 100** |
| Highest consensus target upside | **Sun Pharma — 16.8%** |
| Glenmark quant-performance score | **100 / 100** |
| Glenmark integrated score | **50.0 / 100** |
| Glenmark historical valuation percentile | **70.1** |
| 100k Monte Carlo leader | **Sun Pharma — ~83.3% Rank #1 probability** |
| Preferred stochastic model | **Empirical Bootstrap** |
| Final bootstrap clipping rate | **7.58%** |
| Final governance score | **93.9 / 100** |
| QA status | **111 / 111 checks passed** |

## Why This Project Is Different

### 1. Quant performance is not treated as the whole thesis
Glenmark achieved the strongest historical quant-performance score, yet the integrated model still ranked it below Sun Pharma, Lupin, and Cipla because valuation, risk, profitability, and forward expectations were kept separate.

### 2. Bloomberg beta was replicated rather than simply quoted
A 192-specification beta grid and a controlled one-factor-at-a-time sensitivity study were used to understand benchmark, horizon, frequency, return-convention, excess-return, and winsorization effects.

### 3. Portfolio performance was tested out of sample
Rolling and expanding portfolio strategies were evaluated with strict no-look-ahead logic, monthly rebalancing, turnover, and transaction costs instead of relying only on in-sample efficient frontiers.

### 4. Tail-risk models were challenged statistically
Historical VaR/ES, Gaussian VaR, EWMA, GARCH, Student-t GARCH, and Filtered Historical Simulation were compared using backtests and coverage diagnostics. FHS produced the strongest overall extreme-tail coverage.

### 5. Integrated rankings were attacked with Monte Carlo uncertainty
The research-pillar ranking was challenged with randomized weights. A 100,000-simulation convergence test showed only ~0.008% maximum movement in Rank-1 probabilities between 50k and 100k simulations.

### 6. A weak stochastic specification was rejected
The first Gaussian fundamental simulation produced excessive clipping and was **not accepted**. Four stochastic specifications were then compared, with **Empirical Bootstrap** selected under explicit governance criteria.

### 7. Research score and price uncertainty were separated
Under the final bootstrap engine, Glenmark's integrated-score distribution remained relatively stable while scenario-implied price outcomes changed materially with P/E mean-reversion assumptions — a useful distinction between **research-thesis stability** and **valuation sensitivity**.

## Research Architecture

```mermaid
flowchart TD
    A[Licensed Market & Fundamental Inputs]
    A --> B[MATLAB Quant Engine]
    A --> C[Python Fundamental Engine]

    B --> D[Returns & Beta]
    D --> E[Portfolio Optimization]
    E --> F[OOS Backtesting]
    F --> G[VaR / ES / Stress]
    G --> H[GARCH / Student-t / FHS]

    C --> I[Peer Fundamentals]
    I --> J[Valuation Regime]
    J --> K[Expectations & Analyst Consensus]

    H --> L[Integrated Research Engine]
    K --> L

    L --> M[Scenario Vulnerability]
    L --> N[Monte Carlo Ranking]
    L --> O[Explainability]

    M --> P[Stochastic Simulation]
    N --> P
    P --> Q[Four-Model Comparison]
    Q --> R[Final Empirical Bootstrap]
    R --> S[QA & Governance]

    S --> T[Executive HTML Dashboard]
    S --> U[Final Streamlit App]
```

## MATLAB Quantitative Engine

The MATLAB layer covers:

- market-data audit and cleaning
- return / risk analytics
- Bloomberg beta replication
- controlled beta vulnerability
- Markowitz portfolio optimization
- long-only and max-weight constraints
- covariance shrinkage and conditioning
- expected-return uncertainty
- out-of-sample portfolio backtesting
- transaction-cost sensitivity
- historical and parametric VaR / ES
- Kupiec coverage testing
- ARCH / volatility-clustering diagnostics
- GARCH(1,1)
- multi-start GARCH convergence auditing
- Student-t GARCH
- Filtered Historical Simulation
- model-governance synthesis

![MATLAB Research Architecture](figures/51_MATLAB_Research_Architecture.png)

## Python Research Intelligence

The Python layer covers:

- fundamental-data audit and standardization
- peer KPI analytics
- historical valuation regimes
- integrated quant + fundamental scoring
- forward expectations intelligence
- manually validated Bloomberg consensus extraction
- Plotly research dashboards
- Streamlit research application
- deterministic fundamental / valuation vulnerability
- randomized-weight Monte Carlo ranking
- pairwise outranking probabilities
- explainability and pillar contribution decomposition
- 100k convergence validation
- stochastic fundamental simulation
- four-model stochastic comparison
- empirical-bootstrap calibration
- P/E mean-reversion sensitivity
- final analytical and post-simulation QA

## Integrated Research Framework

The baseline integrated score uses transparent pillar weights:

| Pillar | Weight |
|---|---:|
| Growth | 20% |
| Profitability | 20% |
| Balance Sheet | 15% |
| Valuation | 15% |
| Quant Performance | 20% |
| Risk | 10% |

**Model-confidence scores are intentionally excluded from company scores.** A strong validation result increases confidence in the research framework, not the attractiveness of a particular stock.

## Monte Carlo Ranking Robustness

The integrated ranking is tested under random Dirichlet-distributed pillar weights.

Headline 20k results:

| Company | Rank #1 probability | Top-2 probability | Mean rank |
|---|---:|---:|---:|
| Sun Pharma | **83.31%** | **97.90%** | **1.19** |
| Lupin | 16.51% | 74.78% | 2.14 |
| Cipla | 0.01% | 20.23% | 3.02 |
| Dr Reddy's | 0.12% | 4.87% | 4.15 |
| Glenmark | 0.06% | 2.24% | 4.50 |

![Monte Carlo Leadership Probabilities](figures/P32_Monte_Carlo_Leadership_Probabilities.html)

The 100,000-simulation convergence test retained essentially the same leadership probabilities.

## Glenmark Valuation & Vulnerability

Glenmark currently sits around the **70th historical valuation percentile** across its four-multiple composite framework.

Its five-year rerating includes substantial multiple expansion, while deterministic bear/base/bull and final stochastic scenarios show that **relative research ranking is more stable than scenario-implied equity price**.

Key final stochastic outputs under the central 50% P/E mean-reversion calibration:

| Metric | Result |
|---|---:|
| Preferred model | Empirical Bootstrap |
| Simulation paths | 50,000 |
| Fundamental clipping rate | 7.58% |
| Integrated-score 5/50/95 | 47.96 / 52.42 / 62.42 |
| Implied-price 5/50/95 | ₹307 / ₹3,226 / ₹5,684 |
| Probability positive return | 80.9% |
| Probability loss ≥20% | 13.7% |
| Probability Glenmark Top 3 | 15.2% |

These are **scenario-implied model outputs**, not objective market probabilities or target prices.

## Model Governance

| Governance component | Result |
|---|---:|
| Data readiness | **97.75 / 100** |
| MATLAB model confidence | **90.74 / 100** |
| Fundamental / valuation robustness | **83.14 / 100** |
| Monte Carlo ranking robustness | **82.82 / 100** |
| Stochastic preferred-model governance | **95.0 / 100** |
| Core analytical QA | **67 / 67 passed** |
| Post-simulation QA | **44 / 44 passed** |
| Final governance | **93.9 / 100** |
| Final status | **STRONG / PUBLICATION READY** |

Detailed governance documentation is available in [`docs/model_governance.md`](docs/model_governance.md).

## Interactive Research Outputs

- **Executive dashboard:** [`dashboard/PharmaQuant_Interactive_Research_Dashboard.html`](dashboard/PharmaQuant_Interactive_Research_Dashboard.html)
- **Final Streamlit app:** [`scripts/PYTHON CODES/streamlit_research_app_FINAL_10B.py`](scripts/PYTHON%20CODES/streamlit_research_app_FINAL_10B.py)
- **Methodology:** [`docs/methodology.md`](docs/methodology.md)
- **Architecture:** [`docs/architecture.md`](docs/architecture.md)
- **Data dictionary:** [`docs/data_dictionary.md`](docs/data_dictionary.md)
- **Model governance:** [`docs/model_governance.md`](docs/model_governance.md)

## Repository Structure

```text
pharmaquant-research-lab/
├── dashboard/    # Standalone executive HTML dashboard
├── docs/         # Methodology, architecture, governance, dictionary
├── figures/      # MATLAB PNG evidence + interactive Plotly HTML figures
├── results/      # Aggregate model outputs and validation tables
├── scripts/
│   ├── MATLAB CODES/
│   └── PYTHON CODES/
├── tests/        # Reproducibility smoke tests
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── run_all_python.py
```

## Reproducing the Python Layer

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\run_all_python.py
python .\tests\test_pipeline_outputs.py
python -m compileall .\scripts ".\run_all_python.py" .\tests
streamlit run ".\scripts\PYTHON CODES\streamlit_research_app_FINAL_10B.py"
```

The public repository intentionally excludes raw Bloomberg Terminal exports, screenshots, and restricted source datasets. Users reproducing the complete analysis must supply their own appropriately licensed source data.

## Interpretation Guardrails

PharmaQuant does **not** claim that:

- historical returns predict future performance;
- consensus target prices are guaranteed outcomes;
- stochastic price distributions are objective market probabilities;
- an integrated research score is a buy/sell recommendation;
- strong model governance makes a particular stock inherently attractive.

## Author

**Sayak Pranab Ghosh**  
Department of Management Studies, IIT Roorkee

## License

Original project code and documentation are released under the MIT License unless otherwise stated. Third-party data, trademarks, Bloomberg Terminal content, screenshots, and other proprietary material are not covered by this license.