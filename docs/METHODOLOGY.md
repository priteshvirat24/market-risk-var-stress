# Methodology

Loss is the negative portfolio return times current portfolio value. Historical simulation applies the empirical return distribution directly; the 99th percentile loss is VaR and the mean tail loss at or beyond VaR is ES. Parametric estimates assume multivariate normal returns using the sample covariance matrix. Both methods are one-day, static-position estimates and omit liquidity, transaction costs, and changing exposures.

Backtesting compares next-day realized loss with the prior rolling 250-observation historical VaR; an exception is a loss greater than VaR. This small synthetic sample is only a demonstration. Stress P&L is the first-order weighted sum of factor shocks; no convexity or nonlinear repricing is included.
