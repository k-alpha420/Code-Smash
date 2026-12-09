# Stock Trend Prediction

Collects daily stock data, cleans it, engineers features, compares several machine-learning
models against an "always guess" baseline, and predicts whether a stock closes higher
tomorrow (or in 5 trading days). Includes a Streamlit demo that shows every stage.

> **Important:** daily stock direction is close to random. Expect accuracy around 50-55%, and
> judge a model only by how much it beats the baseline. An accuracy of 90% on this task would
> almost certainly mean data leakage, not a good model. This is an educational project, not
> investment advice.

## Quick start

```
pip install -r requirements.txt
python data_fetch.py                  # downloads data/<TICKER>.csv (edit the ticker at the bottom)
python market_data.py MSFT            # downloads market context (index, VIX, rates/FX) for MSFT's region
streamlit run demo_app.py             # the full demo (fetch button inside the app too)
python train_model.py MSFT            # terminal version: compare models for MSFT (next day)
python train_model.py MSFT 5          # ... predicting 5 trading days ahead
python train_model.py MSFT --context  # ... with market-context features added
python context_ablation.py MSFT       # side-by-side: price-only vs with market context
pytest -q                             # automated tests
```

## How it works

| Stage | File | What happens |
|---|---|---|
| 1. Collect | `data_fetch.py` | Downloads daily OHLCV data from Yahoo Finance (`yfinance`) |
| 2. Clean | `data_preprocessing.py` | 8 checks (types, missing values, bad prices, duplicates, ...); saves the cleaned file and a report of every change |
| 2b. Market context | `market_data.py` | Optional: index, volatility index (VIX), interest rates (US) or USD/INR (India), saved once per region in `data/market/` |
| 3. Features | `train_model.py` | 12 scale-free price features (returns, distance from moving averages, volatility, volume ratio, RSI, range) and the Up/Down label; with context on, up to 12 more (below) |
| 4. Compare models | `model_comparison.py` | Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN, a soft-vote ensemble, and the baseline |
| 5. Evaluate | `model_comparison.py` | Walk-forward cross-validation (always train on the past, test on the future) plus a final unseen test on the newest 20% |
| 6. Judge | `model_comparison.py` | Each model gets GOOD / WEAK / POOR with plain-English reasons |
| 7. Predict | `train_model.py`, `demo_app.py` | Best model is refit on all data and predicts the next move |

Safeguards against leakage: features use only past data; splits are chronological; scaling happens
inside each training fold; for multi-day targets, rows whose labels overlap the validation period
are purged; the test set is never used to choose the model.

## Market context features

Switch on with the checkbox in the demo, `--context` on the command line, or
`train_and_save(..., use_context=True)`. Models and files are saved with a `_ctx` tag, so
price-only and context results sit side by side.

| Region (by ticker) | Series used | Features |
|---|---|---|
| US (`AAPL`) | S&P 500, VIX, 10-year yield | market return 1/5/20d, distance from 50-day average, stock-vs-market relative strength, 60-day beta, VIX level / 5-day change / vs 20-day average, yield change |
| India (`.NS`, `.BO`) | Nifty 50, India VIX, USD/INR, S&P 500 | the same market and VIX features, USD/INR 5/20-day change, S&P 500 1/5-day return |
| Other (`.L`, `.T`, ...) | S&P 500, VIX, 10-year yield | as for US |

Leakage rules: every value is a daily close dated on or before the day being predicted; series
are aligned to the stock's trading days by carrying the last known value forward, never
backward; rolling windows only look back (unit-tested by deleting later data and checking
that old features do not change). Timing assumption: the prediction is made after all of that
day's markets have closed (for a non-US stock using US data, after the US close).
The context file must be refreshed together with the price file ("Fetch latest data" does both).

**Does it help?** Not guaranteed, and this has not been measured on real data here (no network
access while building it). Run `python context_ablation.py <TICKER>` on 10+ years of data and
keep the change only if CV accuracy *and* ROC-AUC improve and the unseen test agrees; moves of
1-3 points are noise. The most plausible gains come from volatility regime (VIX) and, for
non-US stocks, the overnight US move, rather than from raw direction.

## Milestones

| # | Milestone | Status | Where |
|---|---|---|---|
| 1 | Requirements and data gathering | Done | `data_fetch.py` |
| 2 | Financial API and interface | Done | yfinance, `demo_app.py` |
| 3 | Historical data | Done | `data/<TICKER>.csv` |
| 4 | Processing and features | Done | `data_preprocessing.py`, `engineer_features()`, `market_data.py` |
| 5 | ML models | Done | `model_comparison.py` |
| 6 | Predictions | Done | demo tab 6 |
| 7 | Testing and optimisation | Partly done | `tests/` (incl. `test_market_context.py`); regularised models; hyperparameter search not done |
| 8 | Documentation and launch | Partly done | this README; deployment not done |

## Results on real data

Measured on the only real daily series available offline while building this (small samples, so
treat as indicative): Google 2004-2008 (1,047 days) and Apple 2015-2017 (506 days).
Run it on 10 years of your own tickers for the numbers you report.

| Stock | Target | Baseline (CV) | Best model | Best CV accuracy | CV ROC-AUC | Unseen test |
|---|---|---|---|---|---|---|
| GOOG | next day | 52.7% | Gradient Boosting | 53.0% | 0.527 | 47.0% (baseline 41.0%) |
| GOOG | 5 days | 60.0% | Random Forest | 59.2% | 0.531 | 37.7% (baseline 37.2%) |
| AAPL | next day | 50.0% | Logistic Regression | 53.3% | 0.527 | 42.4% (baseline 43.5%) |
| AAPL | 5 days | 49.3% | SVM (RBF) | 51.0% | 0.553 | 62.6% (baseline 34.1%)* |

\* About 90 overlapping days in one trending period; the cross-validated 51% is the number to trust.

Reading: no model reliably beats the baseline. Differences of 1-3 points are within noise (the
standard error of an accuracy on ~200 days is about 3.5 points). Predicting daily direction
from price history alone carries very little signal, which is what market-efficiency theory predicts.

## Limitations and next steps

- Market context is limited to index, VIX, rates / USD-INR; sector indices, commodities and news sentiment are not included.
- No hyperparameter search (settings are regularised defaults chosen in advance).
- One model per ticker; pooling many tickers would give more data.
- No backtest with trading costs: accuracy is not profit.
- Volatility (calm vs turbulent periods) showed more learnable signal than direction in a quick
  test but was not conclusive; a worthwhile extension.
- Not deployed. `streamlit run demo_app.py` works locally.
