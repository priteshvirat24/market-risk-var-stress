# Market Risk Analytics: VaR, Expected Shortfall & Stress Testing

![tests](https://github.com/priteshvirat24/market-risk-var-stress/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![libs](https://img.shields.io/badge/NumPy%20%7C%20SciPy%20%7C%20pandas-informational)

Computes **1-day 99% Value at Risk and Expected Shortfall** for a multi-asset portfolio (equity, government bond, FX) by **historical simulation** and the **parametric variance-covariance** method, attributes risk to its drivers with **component VaR**, **backtests** both models out of sample (Kupiec test, Basel traffic light) and runs **interest-rate, equity and FX stress scenarios** with convexity, then writes charts and commentary for risk stakeholders.

![Backtest](docs/images/backtest.png)

---

## Results

| Measure | Historical simulation | Parametric (normal) |
|---|---|---|
| 1-day 99% VaR | **$170,768** | $144,873 |
| 1-day 99% Expected Shortfall | **$228,142** | $167,053 |
| Backtest exceptions (750 days, 7.5 expected) | 13 · Kupiec p = 0.068 · **Accept** | 16 · Kupiec p = 0.007 · **Reject** |
| Basel traffic light (last 250 days) | 5 → Yellow | 6 → Yellow |

**Key insight:** the normal model's VaR is 15% lower than historical VaR and fails its backtest, because market returns have **fat tails**: extreme days happen far more often than a normal distribution predicts. Historical VaR is used as the primary measure and ES is reported to show how bad the tail is (34% beyond VaR).

| Risk driver | Stand-alone VaR | Component VaR | Share |
|---|---|---|---|
| Equity ($5m) | $140,695 | $110,725 | **73%** |
| Rates ($10m bond, DV01 $4,500) | $75,404 | $18,174 | 12% |
| FX (EUR $3m) | $48,582 | $23,371 | 15% |
| **Total** | $264,681 | **$152,270** | **42% diversification benefit** |

The bond hedges the equity: on bad equity days yields tend to fall, so the bond gains.

| Stress scenario | P&L | × VaR |
|---|---|---|
| Rates +200bp | −$850,000 (convexity +$50,000 vs linear) | 5.0× |
| Equity −20% | −$1,000,000 | 5.9× |
| EUR −10% | −$300,000 | 1.8× |
| **Inflation shock** (eq −15%, +150bp, EUR −5%) | **−$1,546,875** | **9.1×** |
| Flight to quality (eq −25%, −100bp, EUR −8%) | −$1,027,500 (bond +$462,500) | 6.0× |

The worst case is when stocks **and** bonds fall together, so the hedge disappears. VaR alone would never show this.

<p float="left">
  <img src="docs/images/pnl_histogram.png" width="49%" alt="P&L distribution with VaR and ES"/>
  <img src="docs/images/stress.png" width="49%" alt="Stress scenarios"/>
</p>

## How it works

```mermaid
flowchart LR
    D[1,000 days of factor moves<br/>equity, yields, EURUSD] --> P[P&L = moves x sensitivities]
    P --> H[Historical VaR / ES<br/>99th percentile, last 500 days]
    P --> N[Parametric VaR / ES<br/>sqrt of s'Σs, z = 2.3263]
    N --> C[Component VaR<br/>risk drivers]
    P --> B[Rolling backtest<br/>250-day window, no look-ahead]
    B --> K[Kupiec POF +<br/>Basel traffic light]
    S[Stress scenarios<br/>duration + convexity] --> R[Charts +<br/>risk commentary]
    H --> R
    C --> R
    K --> R
```

Core calculations ([`market_risk/var.py`](market_risk/var.py)):

```python
pnl      = (factors * sensitivities).sum(axis=1)        # one dot product per day
loss     = -pnl
hist_var = np.quantile(loss[-500:], 0.99)                # 99th percentile loss
hist_es  = loss[-500:][loss[-500:] >= hist_var].mean()   # average loss beyond VaR
sigma_p  = np.sqrt(s @ cov @ s)                          # portfolio volatility
para_var = mu_loss + norm.ppf(0.99) * sigma_p            # 2.3263 sigma
```

Full method, formulas and limitations: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Quick start

```bash
git clone https://github.com/priteshvirat24/market-risk-var-stress.git
cd market-risk-var-stress
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m market_risk          # add --regenerate to rebuild the market data
pytest -q                      # 8 tests
```

## Tests

| Test | Proves |
|---|---|
| Hand-calculated P&L (−2% equity, +10bp, −1% EUR → −$175,000) | Signs and sensitivities are right |
| VaR/ES on 1..100 | Quantile and tail-average logic |
| Normal VaR = 2.3263σ, ES = 2.665σ | Parametric formula |
| Component VaR sums to portfolio VaR | Euler allocation |
| Kupiec LR = 0 at the expected rate; zone boundaries 4/5/9/10 | Backtest statistics |
| A huge loss on day t isn't in day t's VaR | No look-ahead bias |
| +200bp → −$850,000 | Convexity in the bond repricing |
| End-to-end figures | Reproducible results |

## Outputs

| File | Contents |
|---|---|
| `outputs/risk_metrics.csv` | Historical and parametric VaR/ES, 10-day VaR, portfolio σ |
| `outputs/component_var.csv` | Stand-alone and component VaR by asset |
| `outputs/backtest.csv`, `backtest_summary.csv` | Daily forecasts, exceptions, Kupiec and traffic-light results |
| `outputs/stress_results.csv` | Scenario P&L by asset, convexity effect, multiple of VaR |
| `outputs/risk_commentary.md` | Stakeholder summary |
| `outputs/*.png` | P&L histogram, backtest, stress and component charts |

## Project structure

```
market_risk/
  __init__.py     portfolio sensitivities
  data_gen.py     correlated, fat-tailed synthetic market data (seed 2026)
  var.py          P&L, historical and parametric VaR/ES, component VaR
  backtest.py     rolling backtest, Kupiec POF, Basel traffic light
  stress.py       scenarios with duration + convexity repricing
  charts.py       stakeholder charts
  pipeline.py     orchestration and commentary
data/factor_moves.csv
docs/METHODOLOGY.md
tests/            pytest suite (run in GitHub Actions)
```

## Limitations and next steps

Linear sensitivities (no option gamma/vega), static positions, synthetic data, a single look-back window. Next: Christoffersen independence test, EWMA / filtered historical simulation to react faster to volatility clusters, stressed VaR, 97.5% ES as under Basel FRTB, and Monte Carlo VaR with full repricing.

---

Author: **Pritesh Kumar** · B.Tech, MNIT Jaipur · [LinkedIn](https://linkedin.com/in/pritesh-virat)
