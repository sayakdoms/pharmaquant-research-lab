# Data Dictionary

## Core public-facing outputs

### `Integrated_Quant_Fundamental_Master.csv`
Master peer-research dataset containing growth, profitability, balance-sheet, valuation, quant, risk, integrated score, rank, and model-confidence fields.

### `Consensus_Expectations_Intelligence.csv`
Forward-expectations layer containing FY27E/FY28E growth metrics, margin-change measures, expectations score, rank, and expectations-vs-research gap.

### `Monte_Carlo_Ranking_Robustness.csv`
Randomized-weight ranking statistics including mean rank, rank volatility, Rank-1 probability, Top-2 probability, and stability score.

### `Monte_Carlo_Leadership_100K.csv`
100,000-simulation Rank-1 leadership probabilities.

### `Integrated_Ranking_Explainability_Summary.csv`
Strongest/weakest pillar drivers and robustness metrics.

### `Stochastic_Model_Comparison_11A.csv`
Comparison of Gaussian, Empirical Bootstrap, Student-t, and Winsorized Gaussian specifications.

### `Final_Stochastic_Model_11B.csv`
Final calibrated empirical-bootstrap model including clipping rate, score quantiles, implied-price quantiles, probability metrics, and calibration status.

### `Post_Simulation_Governance_Addendum_11C.csv`
Final governance addendum after stochastic-model selection and post-simulation QA.

## Important note

Raw proprietary source material is excluded from the public repository. Scenario-implied prices are model outputs, not objective market probabilities or recommendations.
