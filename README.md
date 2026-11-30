# Cochrane-Piazzesi vs Timestral

Replication of Cochrane and Piazzesi (2005) on U.S. Treasury excess returns, followed by a comparison with the zero-shot time-series foundation model Timestral.

**Key finding:** the Cochrane-Piazzesi factor does not survive out of sample (expanding-window OOS R² = −0.273 from 1990). Timestral (28M) shows a small positive OOS R² of +0.102 overall, but the edge is concentrated before 2004 and disappears afterward.

---

## 1. Paper replication

### Data
Fama-Bliss monthly zero-coupon yields from WRDS table `crsp.fbyld` (columns `qdate`, `yield1`–`yield5`).  
The file used here ends in **December 2014**. All results are limited by that date.

To rebuild the data file:
```bash
# After connecting to WRDS:
# SELECT qdate, yield1, yield2, yield3, yield4, yield5 FROM crsp.fbyld WHERE qdate >= '1964-01-01'
# Rename to SVENY01–SVENY05 and save as data/raw/fama_bliss_yields.parquet
```

### Excess returns and the CP factor
One-year holding-period excess returns on 2- to 5-year bonds:
```
rx(n) = n·y(n) – (n–1)·y(n–1 next year) – y(1)
```
The Cochrane-Piazzesi factor is the fitted value from a single regression of the average of these excess returns on the five one-year forward rates.

### In-sample result (1964–2003)
- R² = 0.343 (paper range 0.35–0.44)
- Tent-shaped loadings on the forward rates

### Out-of-sample (expanding window from 1990, training stops 12 months before the forecast date)
| Forecast | OOS R² (full) | OOS R² through 2003 | OOS R² from 2004 |
|----------|---------------|---------------------|------------------|
| CP | −0.273 | +0.108 | −1.530 |
| Timestral (28M) | +0.102 | +0.134 | −0.002 |
| Hybrid (50/50) | +0.008 | — | — |

The original tent shape does not travel when coefficients are estimated only on past data. Timestral’s positive full-sample OOS R² is driven by the period through 2003; from 2004 onward it does not beat the historical mean.

---

## 2. Timestral comparison

Timestral is Mistral’s zero-shot time-series foundation model. The **28M-parameter** checkpoint is used without fine-tuning on Treasury data.

At each date in the expanding window it receives recent zero-coupon yields, forecasts the yield curve one year ahead, and the predicted curve is converted into an implied excess return (the same object the CP factor predicts).

Three forecasts are compared under identical trading rules:
- CP factor
- Timestral (28M)
- Hybrid (50/50 average of the two)

### Main strategy rule
6-month exponential moving average of recent absolute forecast errors. The position is scaled down when recent errors are large and is capped at 0.75×.

| Forecast | Sharpe | Ann. return |
|----------|--------|-------------|
| CP | 0.29 | 0.2% |
| Timestral (28M) | 0.35 | 0.3% |
| Hybrid | 0.31 | 0.2% |

### Alternative rule
Hold only when a 3-month EMA of the forecast is above its 12-month SMA.

| Forecast | Sharpe | Ann. return |
|----------|--------|-------------|
| CP | 0.56 | 0.9% |
| Timestral | 0.53 | 0.9% |
| Hybrid | 0.58 | 1.0% |

Strategy returns are overlapping 12-month holding-period excess returns. Sharpe is mean / standard deviation of those annual returns. Drawdown is not reported: compounding overlapping annual returns month-by-month does not produce a meaningful path. Absolute returns are small, as expected for duration timing on Treasury excess returns.

---

## Charts
![CP Factor Fit and Strategy Equity](results/summary_chart.png)

![Strategy Equity Curves](results/equity_curves.png)

## Files
- `results/oos_forecasts_fb.csv` — out-of-sample forecasts from the Fama-Bliss run
- `results/strategy_performance_ema_error.csv` — main strategy
- `results/strategy_performance_dual_ma.csv` — alternative strategy
- `src/` — data loaders, CP factor, Timestral interface, OOS evaluation, strategies, stress skeleton

## Reproduce
Requires Python 3.10+.

```bash
pip install -r requirements.txt
pip install git+https://github.com/mistralai/timestral.git
python scripts/run_all.py
```

Timestral is loaded with:
```python
from timestral import TimestralForecaster
model = TimestralForecaster.from_pretrained("mistralai/Timestral-28M")
```

The pipeline passes the yield data into the OOS step, uses the 28M model, and stops training 12 months before each forecast date so unrealized returns are not used. Results above were produced by this command on the Fama-Bliss file ending December 2014.
