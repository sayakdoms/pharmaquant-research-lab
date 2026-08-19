# Model Governance

PharmaQuant treats governance as a separate analytical layer.

## Principles

1. Validate before modelling.
2. Separate company scores from model confidence.
3. Challenge benchmarks, lookbacks, covariance models, expected returns, volatility models, scoring weights, and stochastic assumptions.
4. Reject weak specifications rather than force them through.
5. Preserve disagreement between analyst consensus, expectations, fundamentals, and quant signals.

## Governance Results

| Component | Result |
|---|---:|
| Data readiness | 97.75 / 100 |
| MATLAB model confidence | 90.74 / 100 |
| Fundamental/valuation robustness | 83.14 / 100 |
| Monte Carlo ranking robustness | 82.82 / 100 |
| Core QA | 67 / 67 passed |
| Post-simulation QA | 44 / 44 passed |
| Preferred stochastic model | Empirical Bootstrap |
| Preferred stochastic-model governance | 95 / 100 |
| Final clipping rate | 7.58% |
| 50k→100k Rank-1 movement | ~0.008% |
| Updated final governance | 93.9 / 100 |
| Final status | **Strong / Publication Ready** |

The original Gaussian stochastic model was flagged for review because its clipping rate was too high. A four-model comparison selected Empirical Bootstrap, which passed the clipping threshold and produced the strongest governance score.

The final central P/E mean-reversion assumption remains 50%, with 25% and 75% used strictly as sensitivity bounds.
