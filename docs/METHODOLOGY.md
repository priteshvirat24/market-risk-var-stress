# Methodology

## Portfolio and risk factors
| Position | Risk factor | Sensitivity | P&L formula |
|---|---|---|---|
| Long $5m equity index | Equity index daily return | $5,000,000 per unit return | 5,000,000 × r_eq |
| Long $10m 5-year government bond (modified duration 4.5) | Daily change in yield, bp | DV01 = $4,500 | −4,500 × Δy_bp |
| Long EUR, $3m equivalent | EURUSD daily return | $3,000,000 per unit return | 3,000,000 × r_fx |

Loss convention: **loss = −P&L**, so a positive number is money lost.

## Market data
1,000 business days of synthetic factor moves (seed 2026): daily volatilities 1.1% / 6bp / 0.5%; correlations equity–yield +0.30, equity–EUR +0.20, yield–EUR −0.10 (Cholesky); Student-t (4 d.o.f.) shocks scaled to unit variance for **fat tails**; a 50-day volatile period at 2.5× volatility. Because the true properties are known, the backtest can show which model captures them.

## Historical simulation
Apply each of the last 500 days of factor moves to **today's** portfolio, giving 500 hypothetical losses. VaR = 99th percentile (linear interpolation, `numpy.quantile`); ES = mean of losses at or beyond VaR. No distributional assumption; limited by the 500-day history and only ~5 tail observations.

## Parametric (variance-covariance)
σ_p = √(sᵀ Σ s) with s the sensitivity vector and Σ the sample covariance of the last 500 days. VaR = μ_loss + z·σ_p with z = Φ⁻¹(0.99) = 2.3263; ES = μ_loss + σ_p·φ(z)/0.01. Assumes normal returns, so it **understates fat-tailed losses**, as the backtest confirms.

## Component VaR
Euler allocation: CVaR_i = s_i (Σs)_i / σ_p × z. Components sum to the zero-mean portfolio VaR. Stand-alone VaR uses each position's own volatility; the gap between the two is the diversification benefit.

## Backtesting
For each of 750 days, VaR is estimated from the **previous 250 days only** (no look-ahead) and compared with that day's loss; loss > VaR is an exception.
- **Kupiec POF**: LR = −2 ln[(1−p)^(n−x) p^x] + 2 ln[(1−x/n)^(n−x) (x/n)^x] ~ χ²(1); reject at 5% if LR > 3.84.
- **Basel traffic light** (last 250 days at 99%): green 0–4, yellow 5–9, red ≥10 exceptions.
- Clustering of exceptions (visible in the backtest chart) is not tested here; Christoffersen's independence test is the next addition.

## Stress testing
Instantaneous shocks applied to current positions. The bond is repriced with **duration and convexity**: ΔP ≈ −DV01·Δy_bp + ½·C·P·Δy² (C = 25, P = $10m), so large moves are not just linear. Scenarios: rates +200bp, equity −20%, EUR −10%, inflation shock (−15% / +150bp / −5%), flight to quality (−25% / −100bp / −8%). Scenario losses are compared with VaR as a multiple.

## 10-day VaR
Shown with the √10 rule as a reference only; valid for i.i.d. returns with constant volatility and linear positions.

## Limitations
Synthetic data; linear sensitivities for VaR (no options/gamma/vega); static positions over the horizon; no liquidity horizon; single 500-day window (no stressed VaR or volatility weighting). Not investment advice or a production model.
