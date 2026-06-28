"""Run all three strategies, generate figures, metrics table, and the HTML site.

Fully offline: reads bundled CSVs under ./data. Produces PNG figures under
docs/figures and a static results site at docs/index.html.
"""
import os
import sys
import json
import datetime as dt

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from qbe import load_universe, Backtest, metrics as M
from qbe.data import data_source
from qbe import tearsheet as T
from strategies import MovingAverageCrossover, CrossSectionalMomentum, MeanReversion

TICKERS = ["SPY", "AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "XOM", "JNJ", "PG", "KO"]
COST_BPS = 1.0
SLIP_BPS = 1.0
FIG_DIR = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

PCT = {"CAGR", "Annual Volatility", "Max Drawdown", "Best Day", "Worst Day",
       "Win Rate", "Total Return", "Avg Daily Turnover"}


def fmt(key, val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "-"
    if key in PCT:
        return f"{val:.2%}"
    if key == "Total Cost Drag":
        return f"{val:.4f}"
    return f"{val:.2f}"


def main():
    prices = load_universe(TICKERS)
    src = data_source()
    print(f"Data source: {src}")
    print(f"Universe: {len(TICKERS)} tickers | {prices.index.min().date()} -> "
          f"{prices.index.max().date()} | {len(prices)} trading days\n")

    strategies = [MovingAverageCrossover(fast=50, slow=200),
                  CrossSectionalMomentum(lookback=252, skip=21, top_frac=0.3),
                  MeanReversion(window=20, z_cap=2.0, entry=1.0)]

    bt = Backtest(prices, cost_bps=COST_BPS, slippage_bps=SLIP_BPS, lag=1)
    results = [bt.run(s, name=s.name) for s in strategies]

    spy = prices["SPY"]
    bench_ret = spy.pct_change().fillna(0.0)
    bench_eq = (1.0 + bench_ret).cumprod()
    bench_metrics = M.tearsheet_metrics(bench_ret)

    order = ["CAGR", "Annual Volatility", "Sharpe", "Sortino", "Max Drawdown",
             "Calmar", "Win Rate", "Total Return", "Avg Daily Turnover"]
    table = pd.DataFrame({r.name: r.summary() for r in results}).reindex(order)
    print(table.to_string())

    T.plot_equity_curve(results, os.path.join(FIG_DIR, "equity_curve.png"),
                        benchmark=bench_eq)
    T.plot_rolling_sharpe(results, os.path.join(FIG_DIR, "rolling_sharpe.png"))
    T.plot_drawdown(results, os.path.join(FIG_DIR, "drawdown.png"))
    for r in results:
        slug = r.name.lower().replace(" ", "_").replace("-", "_")
        T.plot_monthly_heatmap(r, os.path.join(FIG_DIR, f"monthly_{slug}.png"))
    print(f"\nFigures written to {FIG_DIR}")

    payload = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_source": src,
        "period": [str(prices.index.min().date()), str(prices.index.max().date())],
        "trading_days": int(len(prices)),
        "cost_bps": COST_BPS, "slippage_bps": SLIP_BPS,
        "strategies": {r.name: {k: (None if pd.isna(v) else float(v))
                                for k, v in r.metrics.items()} for r in results},
        "benchmark_spy": {k: (None if pd.isna(v) else float(v))
                          for k, v in bench_metrics.items()},
    }
    with open(os.path.join(ROOT, "docs", "metrics.json"), "w") as f:
        json.dump(payload, f, indent=2)

    build_site(results, bench_metrics, src, prices)
    print("Site written to docs/index.html")


def metric_rows(results, bench_metrics):
    keys = ["CAGR", "Annual Volatility", "Sharpe", "Sortino", "Max Drawdown",
            "Calmar", "Win Rate", "Total Return", "Avg Daily Turnover"]
    rows = ""
    for k in keys:
        cells = "".join(f"<td>{fmt(k, r.metrics.get(k))}</td>" for r in results)
        cells += f"<td>{fmt(k, bench_metrics.get(k))}</td>"
        rows += f"<tr><th>{k}</th>{cells}</tr>"
    return rows


def build_site(results, bench_metrics, src, prices):
    docs = os.path.join(ROOT, "docs")
    header_cells = "".join(f"<th>{r.name}</th>" for r in results) + "<th>Buy&amp;Hold SPY</th>"
    rows = metric_rows(results, bench_metrics)

    heatmaps = ""
    for r in results:
        slug = r.name.lower().replace(" ", "_").replace("-", "_")
        heatmaps += (
            '<figure><img src="./figures/monthly_' + slug + '.png" '
            'alt="Monthly returns ' + r.name + '" loading="lazy">'
            '<figcaption>Monthly returns heatmap - ' + r.name + '</figcaption></figure>'
        )

    desc = {
        "MA Crossover": "Long an asset when its 50-day SMA is above its 200-day SMA; capital split equally across all assets currently in an uptrend. Long-only trend following.",
        "Cross-Sectional Momentum": "Each month rank the universe by trailing 12-1 month return; go long the top 30% and short the bottom 30%, dollar-neutral and equal-weight within each leg.",
        "Mean Reversion": "Compute a 20-day rolling z-score of price vs its moving average; bet against deviations (short overbought, long oversold), sized by -z and normalized to unit gross leverage.",
    }
    strat_cards = ""
    for r in results:
        m = r.metrics
        strat_cards += (
            '<div class="card"><h3>' + r.name + '</h3>'
            '<p class="muted">' + desc.get(r.name, "") + '</p>'
            '<ul class="kpis">'
            '<li><span>CAGR</span><b>' + fmt('CAGR', m['CAGR']) + '</b></li>'
            '<li><span>Sharpe</span><b>' + fmt('Sharpe', m['Sharpe']) + '</b></li>'
            "<li><span>Max DD</span><b>" + fmt('Max Drawdown', m['Max Drawdown']) + '</b></li>'
            '</ul></div>'
        )

    period = f"{prices.index.min().date()} to {prices.index.max().date()}"
    css = """
  :root { --bg:#0f1419; --panel:#171c24; --ink:#e6edf3; --muted:#8b949e;
          --accent:#58a6ff; --line:#2a313c; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; line-height:1.55; }
  header { padding:48px 24px 28px; max-width:1040px; margin:0 auto; }
  h1 { font-size:2rem; margin:0 0 6px; }
  h2 { border-bottom:1px solid var(--line); padding-bottom:8px; margin-top:48px; }
  main { max-width:1040px; margin:0 auto; padding:0 24px 64px; }
  .muted { color:var(--muted); }
  .badge { display:inline-block; background:var(--panel); border:1px solid var(--line);
           border-radius:999px; padding:4px 12px; font-size:.8rem; margin:4px 6px 0 0; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:16px; margin-top:20px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:18px; }
  .card h3 { margin:0 0 8px; color:var(--accent); }
  .kpis { list-style:none; padding:0; margin:14px 0 0; display:flex; gap:18px; }
  .kpis li { display:flex; flex-direction:column; }
  .kpis span { font-size:.72rem; color:var(--muted); text-transform:uppercase; }
  .kpis b { font-size:1.15rem; }
  table { width:100%; border-collapse:collapse; margin-top:18px; font-variant-numeric:tabular-nums; }
  th,td { padding:9px 12px; text-align:right; border-bottom:1px solid var(--line); }
  th:first-child, td:first-child { text-align:left; }
  thead th { color:var(--accent); }
  tbody th { color:var(--muted); font-weight:500; }
  figure { margin:24px 0; }
  figure img { width:100%; border:1px solid var(--line); border-radius:10px; background:#fff; }
  figcaption { color:var(--muted); font-size:.85rem; margin-top:8px; text-align:center; }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:8px; }
  a { color:var(--accent); }
  code { background:var(--panel); padding:2px 6px; border-radius:6px; }
  footer { border-top:1px solid var(--line); margin-top:48px; padding-top:18px; color:var(--muted); font-size:.85rem; }
"""
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Quant Backtesting Engine - Results</title><style>' + css + '</style></head><body>'
        '<header><h1>Quant Backtesting Engine</h1>'
        '<p class="muted">A vectorized + event-style backtesting engine in Python with '
        'portfolio accounting, transaction costs, slippage and position sizing. Three '
        'strategies evaluated on a 10-name US equity universe.</p><div>'
        '<span class="badge">Data: ' + src + '</span>'
        '<span class="badge">Period: ' + period + '</span>'
        '<span class="badge">' + str(len(prices)) + ' trading days</span>'
        '<span class="badge">Costs: ' + f"{COST_BPS:.0f}" + 'bps + ' + f"{SLIP_BPS:.0f}" + 'bps slippage / side</span>'
        '<span class="badge"><a href="https://github.com/maddoxk/quant-backtesting-engine">Source on GitHub</a></span>'
        '</div></header><main>'
        '<section><h2>Strategies</h2><div class="cards">' + strat_cards + '</div></section>'
        '<section><h2>Performance Summary</h2>'
        '<p class="muted">All figures are net of ' + f"{COST_BPS:.0f}" + 'bps commission and '
        + f"{SLIP_BPS:.0f}" + 'bps slippage per side, with a 1-bar execution lag to avoid '
        'look-ahead. Sharpe/Sortino annualized at 252 trading days.</p>'
        '<div style="overflow-x:auto"><table><thead><tr><th>Metric</th>' + header_cells +
        '</tr></thead><tbody>' + rows + '</tbody></table></div></section>'
        '<section><h2>Equity Curves</h2><figure>'
        '<img src="./figures/equity_curve.png" alt="Equity curves" loading="lazy">'
        '<figcaption>Growth of $1, net of costs, log scale, vs buy-and-hold SPY.</figcaption>'
        '</figure></section>'
        '<section><h2>Risk</h2><div class="grid2">'
        '<figure><img src="./figures/rolling_sharpe.png" alt="Rolling Sharpe" loading="lazy">'
        '<figcaption>126-day rolling annualized Sharpe ratio.</figcaption></figure>'
        '<figure><img src="./figures/drawdown.png" alt="Drawdown" loading="lazy">'
        '<figcaption>Drawdown from running peak equity.</figcaption></figure>'
        '</div></section>'
        '<section><h2>Monthly Returns</h2>' + heatmaps + '</section>'
        '<footer><p>Generated by <code>run_backtests.py</code>. Reproducible offline from bundled '
        'CSVs. Not investment advice; for research/portfolio demonstration only.</p>'
        '<p>(c) 2026 Maddox Krape - MIT License.</p></footer></main></body></html>'
    )
    with open(os.path.join(docs, "index.html"), "w") as f:
        f.write(html)
    open(os.path.join(docs, ".nojekyll"), "w").close()


if __name__ == "__main__":
    main()
