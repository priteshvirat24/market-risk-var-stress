# Market Risk Analytics: VaR & Stress Testing

Multi-asset portfolio market risk example using reproducible synthetic daily returns. Computes 1-day 99% VaR and Expected Shortfall by historical simulation and parametric variance-covariance, backtests historical 99% VaR exceptions, applies equity, rates, and FX shocks, and writes risk driver commentary.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m market_risk.analytics --output outputs
```

The demo uses 500 simulated business days and a three-asset portfolio. Results are illustrative, not investment advice or a production model. Method assumptions and backtest limitations are in `docs/METHODOLOGY.md`.
