# Quant Backtesting Engine

A vectorized, look-ahead-safe **equity backtesting engine** in Python with realistic portfolio
accounting — transaction costs, slippage, position sizing, and a full performance tearsheet
(CAGR, Sharpe, Sortino, max drawdown, rolling Sharpe, drawdown path, monthly-returns heatmaps).
Three classic strategies are implemented and evaluated on an 11-year, 10-name US equity universe.

**Live research site:** https://maddoxk.github.io/quant-backtesting-engine/

[![CI](https://github.com/maddoxk/quant-backtesting-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/maddoxk/quant-backtesting-engine/actions/workflows/ci.yml)

---

## Results at a glance

All figures are **net** of 1 bps commission + 1 bps slippage per side, with a 1-bar execution lag
to prevent look-ahead. Period: **2014-01-02 → 2024-12-30** (2,767 trading days).

| Metric | MA Crossover | Cross-Sectional Momentum | Mean Reversion | Buy & Hold SPY |
|---|---:|---:|---:|---:|
| CAGR | **18.43%** | 0.73% | -4.98% | 13.20% |
| Annual Volatility | 17.08% | 21.31% | 16.37% | 17.13% |
| Sharpe | **1.08** | 0.14 | -0.23 | 0.81 |
| Sortino | 0.99 | 0.13 | -0.23 | 0.76 |
| Max Drawdown | -29.10% | -49.26% | -50.46% | -33.72% |
| Calmar | 0.63 | 0.01 | -0.10 | 0.39 |
| Total Return | **540.58%** | 8.30% | -42.93% | 290.23% |

The **50/200 moving-average crossover** is the standout: a Sharpe of **1.08** and an **18.4% CAGR**,
beating buy-and-hold SPY (Sharpe 0.81, CAGR 13.2%) on both return and risk-adjusted return, with a
shallower max drawdown (-29% vs -34%). The long/short momentum and mean-reversion books underperform
on this small, highly-correlated mega-cap universe — an honest, instructive result that the engine
surfaces correctly.

### Equity curves
![Equity curves](docs/figures/equity_curve.png)

### Rolling Sharpe & drawdown
![Rolling Sharpe](docs/figures/rolling_sharpe.png)
![Drawdown](docs/figures/drawdown.png)

### Monthly returns heatmap (MA Crossover)
![Monthly returns heatmap](docs/figures/monthly_ma_crossover.png)

---

## Architecture

```
prices (CSV panel)
      │
      ▼
strategy(prices) ──► target weights (DataFrame, columns = assets)
      │
      ▼
simulate_portfolio()   ← lags weights 1 bar (no look-ahead), applies asset returns,
      │                   charges turnover × (cost_bps + slippage_bps)
      ▼
net returns ──► tearsheet_metrics() ──► CAGR / Sharpe / Sortino / MaxDD / Calmar …
      │
      ▼
tearsheet plots (matplotlib) + static HTML results site (docs/)
```

| Module | Responsibility |
|---|---|
| `src/qbe/data.py` | Load aligned price panels from bundled CSVs (fully offline). |
| `src/qbe/portfolio.py` | Vectorized weight-based P&L: lagged weights, turnover, costs, slippage. |
| `src/qbe/metrics.py` | CAGR, Sharpe, Sortino, max drawdown, Calmar, rolling Sharpe, monthly tables. |
| `src/qbe/engine.py` | `Backtest` orchestrator: strategy → portfolio → metrics → `BacktestResult`. |
| `src/qbe/tearsheet.py` | Matplotlib tearsheet figures (equity, rolling Sharpe, drawdown, heatmap). |
| `strategies/` | The three strategy implementations. |
| `run_backtests.py` | End-to-end driver → figures, `metrics.json`, and the HTML site. |

### Accounting convention (no look-ahead)
`weights` are *target* weights decided at the **close of day t** using information up to t. They are
shifted forward by `lag=1` bar before earning returns, so a decision made today first affects
tomorrow's P&L. Turnover is the sum of absolute changes in effective weights; cost drag each bar is
`turnover × (cost_bps + slippage_bps) / 10_000`. This is unit-tested directly (see below).

---

## Strategies

1. **Moving-average crossover** (trend following, long-only) — long an asset when its 50-day SMA is
   above its 200-day SMA; capital split equally across all assets currently in an uptrend.
2. **Cross-sectional momentum** (long/short, monthly rebalance) — rank the universe by trailing
   12-1 month return; long the top 30%, short the bottom 30%, dollar-neutral, equal-weight per leg.
3. **Mean reversion** (long/short, z-score) — 20-day rolling z-score of price vs its moving average;
   short overbought / long oversold, sized by `-z`, normalized to unit gross leverage daily.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the full pipeline: backtests → figures → metrics.json → docs/index.html
python run_backtests.py

# Run the test suite (P&L accounting correctness, metrics, strategies)
python -m pytest -q
```

The engine is **fully offline** — it reads the bundled CSVs under `data/`. No live API call happens
at run or CI time.

---

## Data

`data/*.csv` contains daily auto-adjusted OHLCV for 10 US equities (SPY, AAPL, MSFT, GOOGL, AMZN,
JPM, XOM, JNJ, PG, KO) over 2014–2024, seeded once from Yahoo Finance via `fetch_data.py`. The data
is **committed** so the project is reproducible without any network access. To re-seed:

```bash
pip install yfinance
python fetch_data.py
```

---

## Tests

20 pytest cases covering:

- **P&L accounting** — gross return equals `Σ(weightᵢ × returnᵢ)`; positions and returns reconcile;
  costs equal `turnover × rate`; transaction costs strictly reduce net P&L; a flat book earns zero.
- **No look-ahead** — the first lagged weight is flat, so the first bar earns nothing.
- **Metrics** — Sharpe/Sortino/CAGR/drawdown computed against hand-checked fixtures.
- **Strategies** — weights are well-formed, bounded, and dollar-neutral where specified.

```bash
$ python -m pytest -q
....................                                                     [100%]
20 passed
```

---

## Tech stack

Python 3.12 · NumPy · pandas · SciPy · matplotlib · statsmodels · pytest · GitHub Actions (CI +
Pages). Static results site is plain HTML with committed matplotlib PNG figures (no JS build step).

## License

MIT © 2026 Maddox Krape. Not investment advice; for research and portfolio demonstration only.
