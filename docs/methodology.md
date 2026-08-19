# Methodology

PharmaQuant is a multi-layer equity-research framework built to keep quantitative performance, fundamentals, valuation, expectations, risk, and governance analytically distinct before integration.

## MATLAB Quantitative Layer

The MATLAB workflow covers data audit, return/performance analytics, Bloomberg beta replication, controlled sensitivity, constrained portfolio optimization, covariance robustness, expected-return vulnerability, out-of-sample backtesting, transaction-cost sensitivity, VaR/ES, ARCH/GARCH diagnostics, GARCH convergence auditing, Student-t GARCH, filtered historical simulation, and model-governance synthesis.

## Python Fundamental Layer

The Python workflow standardizes peer fundamentals, income statements, balance sheets, cash flow, historical valuation, earnings surprises, and analyst-consensus information. It then computes growth, profitability, balance-sheet, valuation, expectations, and consensus analytics.

## Integrated Score

Baseline pillar weights:

| Pillar | Weight |
|---|---:|
| Growth | 20% |
| Profitability | 20% |
| Balance Sheet | 15% |
| Valuation | 15% |
| Quant Performance | 20% |
| Risk | 10% |

Model-confidence scores remain separate from company scores.

## Vulnerability & Robustness

The project includes deterministic scenario stress, randomized-weight Monte Carlo ranking, pairwise outranking probabilities, contribution decomposition, and peer-median explainability.

## Stochastic Research

Four stochastic specifications are compared: Gaussian, empirical bootstrap, Student-t, and winsorized Gaussian. The Gaussian baseline is rejected for excessive clipping. Empirical bootstrap is selected under explicit governance criteria.

The final bootstrap model tests P/E mean reversion at 25%, 50%, and 75%; 50% is retained as the pre-specified central calibration.

## Core Interpretation

The final simulation result shows that Glenmark's **relative research-score distribution is materially more stable than its scenario-implied price distribution**, indicating valuation sensitivity rather than ranking instability.

## Limitations

The peer universe is small, historical annual fundamental calibration is limited, valuation mean reversion is an assumption, some analyst-consensus values were manually validated from Bloomberg screenshots, and stochastic outputs remain model-dependent.
